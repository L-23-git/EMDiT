#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from data_utils import (
    caption_text,
    image_basename,
    read_caption_records,
    require_files,
    split_indices,
)
from embedding_utils import load_embedding_payload, validate_embedding_image_order
from modeling import (
    build_projector,
    build_prompt_ids,
    build_training_batch,
    load_tokenizer_and_model,
    resolve_device,
)

DEFAULT_PROMPT = "Describe the visual content in one concise sentence.\nCaption:"

class FeatureCaptionDataset(Dataset):
    def __init__(
        self,
        features: torch.Tensor,
        captions: List[str],
        indices: List[int],
    ):
        self.features = features
        self.captions = captions
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, str]:
        index = self.indices[item]
        return self.features[index], self.captions[index]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the UMBRAE-compatible soft-prefix text decoder."
    )
    parser.add_argument("--captions", required=True)
    parser.add_argument("--text-embeddings", required=True)
    parser.add_argument("--text-feature-key", default="object")
    parser.add_argument(
        "--embedding-key",
        default="auto",
        help="Tensor key in the embedding checkpoint, or auto.",
    )
    parser.add_argument("--caption-key", default="object")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-VL-7B-Instruct",
    )
    parser.add_argument(
        "--model-type",
        choices=("auto", "causal", "qwen2_5_vl"),
        default="auto",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="bf16",
    )
    parser.add_argument("--prefix-tokens", type=int, default=8)
    parser.add_argument("--projection-hidden", type=int, default=2048)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument(
        "--split-level",
        choices=("class", "image"),
        default="class",
    )
    parser.add_argument("--images-per-class", type=int, default=10)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--train-log-every", type=int, default=50)
    parser.add_argument("--eval-log-every", type=int, default=10)
    args = parser.parse_args()
    if args.gradient_accumulation <= 0:
        parser.error("--gradient-accumulation must be positive")
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    return args

def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def validation_loss(
    projector: torch.nn.Module,
    tokenizer,
    model: torch.nn.Module,
    dataset: FeatureCaptionDataset,
    prompt_ids: torch.Tensor,
    device: torch.device,
    batch_size: int,
    max_length: int,
    log_every: int,
) -> float:
    projector.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    weighted_loss = 0.0
    total_samples = 0
    with torch.inference_mode():
        for batch_index, (features, captions) in enumerate(loader, 1):
            inputs_embeds, attention_mask, labels = build_training_batch(
                projector,
                tokenizer,
                model,
                features,
                captions,
                prompt_ids,
                device,
                max_length,
            )
            output = model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            batch_count = len(features)
            weighted_loss += float(output.loss.detach().cpu()) * batch_count
            total_samples += batch_count
            if log_every > 0 and (
                batch_index % log_every == 0 or batch_index == len(loader)
            ):
                print(
                    f"Validation loss: {batch_index}/{len(loader)} batches",
                    flush=True,
                )
    if total_samples == 0:
        raise ValueError("Validation split is empty")
    return weighted_loss / total_samples

def checkpoint_payload(
    args: argparse.Namespace,
    projector: torch.nn.Module,
    epoch: int,
    train_loss: float,
    val_loss: float,
) -> Dict[str, object]:
    return {
        "format": "text_decoder_umbrae_v2",
        "projector": projector.state_dict(),
        "projector_config": projector.config(),
        "model": args.model,
        "model_type": args.model_type,
        "dtype": args.dtype,
        "caption_key": args.caption_key,
        "text_feature_key": args.text_feature_key,
        "embedding_key": args.embedding_key,
        "prompt": args.prompt,
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "selection_metric": "validation_loss",
    }

def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    require_files(
        [
            ("captions", args.captions),
            ("text embeddings", args.text_embeddings),
        ]
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = read_caption_records(args.captions)
    features, payload, selected_embedding_key = load_embedding_payload(
        args.text_embeddings,
        embedding_key=args.embedding_key,
        text_feature_key=args.text_feature_key,
    )
    if features.ndim != 2:
        raise ValueError(
            "Training expects one embedding per image, shaped [N,D]; "
            f"got {tuple(features.shape)}. Aggregate trials before training."
        )
    if len(records) != len(features):
        raise ValueError(
            f"Caption/embedding count mismatch: {len(records)} vs {len(features)}"
        )
    validate_embedding_image_order(
        features,
        payload,
        [record["image"] for record in records],
    )

    if args.limit:
        if args.limit > len(records):
            raise ValueError(
                f"--limit={args.limit} exceeds dataset size {len(records)}"
            )
        records = records[: args.limit]
        features = features[: args.limit]

    captions = [caption_text(record, args.caption_key) for record in records]

    train_indices, val_indices = split_indices(
        records,
        images_per_class=args.images_per_class,
        val_ratio=args.val_ratio,
        seed=args.seed,
        split_level=args.split_level,
    )
    if args.max_val_samples and len(val_indices) > args.max_val_samples:
        rng = random.Random(args.seed)
        val_indices = rng.sample(val_indices, args.max_val_samples)

    train_images = [records[index]["image"] for index in train_indices]
    val_images = [records[index]["image"] for index in val_indices]
    image_overlap = sorted(
        {image_basename(image) for image in train_images}
        & {image_basename(image) for image in val_images}
    )
    if image_overlap:
        raise ValueError(
            "Image leakage between train and validation split: "
            + ", ".join(image_overlap[:10])
        )
    (output_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "split_level": args.split_level,
                "seed": args.seed,
                "train_indices": train_indices,
                "validation_indices": val_indices,
                "train_images": train_images,
                "validation_images": val_images,
                "image_overlap": image_overlap,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    train_dataset = FeatureCaptionDataset(
        features,
        captions,
        train_indices,
    )
    val_dataset = FeatureCaptionDataset(
        features,
        captions,
        val_indices,
    )

    device = resolve_device(args.device, require_cuda=False)
    if device.type != "cuda":
        print(
            "Warning: training on CPU will be extremely slow.",
            flush=True,
        )
    tokenizer, model = load_tokenizer_and_model(args)
    model.to(device)
    embedding_layer = model.get_input_embeddings()
    if embedding_layer is None:
        raise RuntimeError("The LLM has no input embedding layer")
    output_dim = int(embedding_layer.embedding_dim)
    projector = build_projector(
        input_dim=features.shape[-1],
        hidden_dim=args.projection_hidden,
        output_dim=output_dim,
        prefix_tokens=args.prefix_tokens,
    ).to(device)
    prompt_ids = build_prompt_ids(tokenizer, args.prompt, device)

    optimizer = torch.optim.AdamW(
        projector.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    if len(loader) == 0:
        raise ValueError("Training split is empty")

    run_config = {
        **vars(args),
        "embedding_key_resolved": selected_embedding_key,
        "embedding_shape": list(features.shape),
        "train_samples": len(train_indices),
        "validation_samples": len(val_indices),
        "llm_hidden_dim": output_dim,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(run_config, indent=2), flush=True)

    history = []
    best_val_loss = math.inf
    for epoch in range(1, args.epochs + 1):
        projector.train()
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        batches = 0

        for step, (batch_features, batch_captions) in enumerate(loader, 1):
            inputs_embeds, attention_mask, labels = build_training_batch(
                projector,
                tokenizer,
                model,
                batch_features,
                batch_captions,
                prompt_ids,
                device,
                args.max_length,
            )
            output = model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            loss = output.loss / args.gradient_accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {epoch}, step {step}"
                )
            loss.backward()
            loss_sum += float(loss.detach().cpu()) * args.gradient_accumulation
            batches += 1

            if args.train_log_every > 0 and step % args.train_log_every == 0:
                print(
                    f"Epoch {epoch}/{args.epochs} | "
                    f"step {step}/{len(loader)} | "
                    f"loss={loss_sum / batches:.6f}",
                    flush=True,
                )

            if step % args.gradient_accumulation == 0:
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        projector.parameters(),
                        args.max_grad_norm,
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        if batches % args.gradient_accumulation:
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    projector.parameters(),
                    args.max_grad_norm,
                )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        train_loss = loss_sum / max(batches, 1)
        val_loss = validation_loss(
            projector,
            tokenizer,
            model,
            val_dataset,
            prompt_ids,
            device,
            args.eval_batch_size,
            args.max_length,
            args.eval_log_every,
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
        }
        history.append(record)
        (output_dir / "history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.6f} | "
            f"validation_loss={val_loss:.6f}",
            flush=True,
        )

        payload_to_save = checkpoint_payload(
            args,
            projector,
            epoch,
            train_loss,
            val_loss,
        )
        torch.save(payload_to_save, output_dir / "last.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            payload_to_save["best_validation_loss"] = best_val_loss
            torch.save(payload_to_save, output_dir / "best.pt")

        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(
                payload_to_save,
                output_dir / f"epoch_{epoch:03d}.pt",
            )

    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best decoder: {output_dir / 'best.pt'}")

if __name__ == "__main__":
    main()
