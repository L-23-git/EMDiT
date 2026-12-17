#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import MMDiTPrior, generate_mm_embeddings
from .scheduler import DDPMSchedulerLite
from .utils import load_tensor

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", required=True)
    parser.add_argument("--eeg-embeddings", required=True)
    parser.add_argument("--clip-embeddings", required=True)
    parser.add_argument("--text-embeddings", required=True)
    parser.add_argument("--text-feature-key", default="object")
    parser.add_argument("--subject-id", type=int, required=True)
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
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional prefix length for a quick diagnostic run.",
    )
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

def generate_from_conditions(
    model,
    scheduler,
    base_features,
    condition_indices,
    condition_values,
    target_indices,
    subject_ids,
    args,
):
    if len(condition_indices) != len(condition_values):
        raise ValueError("Condition index/value counts differ")

    condition_features = torch.zeros_like(base_features)
    for index, value in zip(condition_indices, condition_values):
        condition_features[:, index] = value

    return generate_mm_embeddings(
        model,
        scheduler,
        condition_features,
        target_indices,
        condition_indices,
        num_inference_steps=args.inference_steps,
        guidance_scale=args.guidance_scale,
        generator=torch.Generator(device=base_features.device).manual_seed(
            args.seed
        ),
        subject_ids=subject_ids,
    )

def save_scenario(output_dir, name, generated, target_indices, targets):
    scenario = {}
    for index in target_indices:
        modality = ("eeg", "image", "text")[index]
        prediction = generated[:, index].cpu()
        target = targets[:, index].cpu()
        torch.save(prediction, output_dir / f"{name}_{modality}.pt")
        scenario[modality] = embedding_metrics(prediction, target)
    return scenario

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
    if not 0 <= args.subject_id < model.num_subjects:
        raise ValueError(
            f"subject-id {args.subject_id} is outside "
            f"[0, {model.num_subjects - 1}]"
        )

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

    if args.max_samples:
        eeg = eeg[: args.max_samples]
        image = image[: args.max_samples]
        text = text[: args.max_samples]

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

    image_only = generate_from_conditions(
        model,
        scheduler,
        features,
        (0,),
        (features[:, 0],),
        (1,),
        subject_ids,
        args,
    )
    results["eeg_to_image"] = save_scenario(
        output_dir,
        "eeg_to_image",
        image_only,
        (1,),
        features,
    )

    text_only = generate_from_conditions(
        model,
        scheduler,
        features,
        (2,),
        (features[:, 2],),
        (1,),
        subject_ids,
        args,
    )
    results["text_to_image_gt"] = save_scenario(
        output_dir,
        "text_to_image_gt",
        text_only,
        (1,),
        features,
    )

    eeg_and_gt_text = generate_from_conditions(
        model,
        scheduler,
        features,
        (0, 2),
        (features[:, 0], features[:, 2]),
        (1,),
        subject_ids,
        args,
    )
    results["eeg_text_to_image_gt"] = save_scenario(
        output_dir,
        "eeg_text_to_image_gt",
        eeg_and_gt_text,
        (1,),
        features,
    )

    predicted_text_generation = generate_from_conditions(
        model,
        scheduler,
        features,
        (0,),
        (features[:, 0],),
        (2,),
        subject_ids,
        args,
    )
    predicted_text = predicted_text_generation[:, 2]
    results["eeg_to_text"] = save_scenario(
        output_dir,
        "eeg_to_text",
        predicted_text_generation,
        (2,),
        features,
    )

    eeg_and_predicted_text = generate_from_conditions(
        model,
        scheduler,
        features,
        (0, 2),
        (features[:, 0], predicted_text),
        (1,),
        subject_ids,
        args,
    )
    results["eeg_text_to_image_predicted"] = save_scenario(
        output_dir,
        "eeg_text_to_image_predicted",
        eeg_and_predicted_text,
        (1,),
        features,
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    for scenario, modalities in results.items():
        for modality, metrics in modalities.items():
            print(
                f"{scenario} | {modality} | "
                f"cos={metrics['cosine_mean']:.4f} | "
                f"top1={metrics['top1']:.4f} | "
                f"top5={metrics['top5']:.4f}"
            )
    print(f"Saved evaluation to: {output_dir}")

if __name__ == "__main__":
    main()
