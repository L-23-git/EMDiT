#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import MODALITIES, MMDiTPrior, generate_mm_embeddings
from .scheduler import DDPMSchedulerLite
from .train import TASKS
from .utils import load_tensor

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", required=True)
    parser.add_argument("--eeg-embeddings", required=True)
    parser.add_argument("--clip-embeddings", required=True)
    parser.add_argument("--text-embeddings", required=True)
    parser.add_argument("--text-feature-key", default="object")
    parser.add_argument("--subject-id", type=int, required=True)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=tuple(TASKS),
        default=["eeg_to_image", "eeg_to_text", "eeg_to_image_text"],
    )
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--inference-steps", type=int, default=50)
    parser.add_argument(
        "--scheduler",
        choices=("diffusers", "lite"),
        default="diffusers",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()

def load_text_features(path, key):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    feature_key = f"text_{key}"
    if feature_key not in payload:
        raise ValueError(
            f"Missing {feature_key} in {path}; available={list(payload)}"
        )
    return payload[feature_key].float().contiguous()

def embedding_metrics(prediction, target):
    prediction = F.normalize(prediction.float(), dim=-1)
    target = F.normalize(target.float(), dim=-1)
    similarity = prediction @ target.T
    ranks = (similarity > similarity.diag()[:, None]).sum(dim=1) + 1
    cosine = F.cosine_similarity(prediction, target, dim=-1)
    return {
        "mse": float(F.mse_loss(prediction, target)),
        "cosine_mean": float(cosine.mean()),
        "top1": float((ranks <= 1).float().mean()),
        "top5": float((ranks <= 5).float().mean()),
        "rank_mean": float(ranks.float().mean()),
    }

def main():
    args = parse_args()
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    checkpoint = torch.load(
        args.prior,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("format") != "mm_dit_prior_multisubject_v1":
        raise ValueError(
            f"Unsupported checkpoint format: {checkpoint.get('format')}"
        )

    model = MMDiTPrior(**checkpoint["config"]).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    if args.scheduler == "diffusers":
        from diffusers.schedulers import DDPMScheduler

        scheduler = DDPMScheduler()
    else:
        scheduler = DDPMSchedulerLite()
        scheduler.to(device)

    eeg = load_tensor(args.eeg_embeddings)
    image = load_tensor(
        args.clip_embeddings,
        preferred_key="img_features",
    )
    text = load_text_features(args.text_embeddings, args.text_feature_key)
    if not (len(eeg) == len(image) == len(text)):
        raise ValueError(
            "Test EEG/image/text counts differ: "
            f"{len(eeg)}, {len(image)}, {len(text)}"
        )

    features = torch.stack([eeg, image, text], dim=1).to(device)
    subject_ids = torch.full(
        (len(features),),
        args.subject_id,
        dtype=torch.long,
        device=device,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for task_name in args.tasks:
        task = TASKS[task_name]
        target_indices = tuple(task["targets"])
        condition_indices = tuple(task["conditions"])
        condition_features = torch.zeros_like(features)
        for index in condition_indices:
            condition_features[:, index] = features[:, index]

        generated = generate_mm_embeddings(
            model,
            scheduler,
            condition_features,
            target_indices,
            condition_indices,
            num_inference_steps=args.inference_steps,
            guidance_scale=args.guidance_scale,
            generator=torch.Generator(device=device).manual_seed(args.seed),
            subject_ids=subject_ids,
        )

        task_result = {}
        for index in target_indices:
            modality = MODALITIES[index]
            prediction = generated[:, index].cpu()
            torch.save(
                prediction,
                output_dir / f"{task_name}_{modality}.pt",
            )
            task_result[modality] = embedding_metrics(
                prediction,
                features[:, index].cpu(),
            )
        results[task_name] = task_result

        for modality, metrics in task_result.items():
            print(
                f"{task_name} | {modality} | "
                f"cos={metrics['cosine_mean']:.4f} | "
                f"top1={metrics['top1']:.4f} | "
                f"top5={metrics['top5']:.4f}"
            )

    (output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    print(f"Saved evaluation to: {output_dir}")

if __name__ == "__main__":
    main()
