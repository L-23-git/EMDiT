#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from torch.utils.data import DataLoader, TensorDataset

from data_utils import (
    caption_text,
    read_caption_records,
    reference_texts,
    require_files,
    select_indices,
)
from embedding_utils import (
    aggregate_embedding_trials,
    load_embedding_payload,
    validate_embedding_image_order,
)
from modeling import (
    build_prompt_ids,
    generate_captions,
    load_checkpoint,
    load_tokenizer_and_model,
    projector_from_checkpoint,
    resolve_device,
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode text embeddings with a trained projector."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--generated-embeddings", required=True)
    parser.add_argument("--captions", required=True)
    parser.add_argument("--caption-key", default=None)
    parser.add_argument("--text-feature-key", default=None)
    parser.add_argument("--embedding-key", default=None)
    parser.add_argument(
        "--split-level",
        choices=("test", "class", "image"),
        default="test",
    )
    parser.add_argument("--images-per-class", type=int, default=10)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials-per-image", type=int, default=1)
    parser.add_argument(
        "--trial-aggregate",
        choices=("mean", "first"),
        default="mean",
    )
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--model-type",
        choices=("auto", "causal", "qwen2_5_vl"),
        default=None,
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=("auto", "bf16", "fp16", "fp32"),
        default=None,
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--output", required=True)
    return parser.parse_args()

def resolve_checkpoint_value(
    command_value: Any,
    checkpoint: Dict[str, Any],
    key: str,
    default: Any,
) -> Any:
    if command_value is not None:
        return command_value
    return checkpoint.get(key, default)

def main() -> None:
    args = parse_args()
    require_files(
        [
            ("checkpoint", args.checkpoint),
            ("generated embeddings", args.generated_embeddings),
            ("captions", args.captions),
        ]
    )
    if args.trials_per_image <= 0:
        raise ValueError("--trials-per-image must be positive")

    checkpoint = load_checkpoint(args.checkpoint)
    caption_key = resolve_checkpoint_value(
        args.caption_key,
        checkpoint,
        "caption_key",
        "object",
    )
    text_feature_key = resolve_checkpoint_value(
        args.text_feature_key,
        checkpoint,
        "text_feature_key",
        "object",
    )
    embedding_key = resolve_checkpoint_value(
        args.embedding_key,
        checkpoint,
        "embedding_key",
        "auto",
    )
    model_name = resolve_checkpoint_value(
        args.model,
        checkpoint,
        "model",
        "Qwen/Qwen2.5-VL-7B-Instruct",
    )
    model_type = resolve_checkpoint_value(
        args.model_type,
        checkpoint,
        "model_type",
        "auto",
    )
    dtype = resolve_checkpoint_value(
        args.dtype,
        checkpoint,
        "dtype",
        "bf16",
    )
    prompt = resolve_checkpoint_value(
        args.prompt,
        checkpoint,
        "prompt",
        "Describe the visual content in one concise sentence.\nCaption:",
    )

    records = read_caption_records(args.captions)
    selected_indices = select_indices(
        records,
        split_level=args.split_level,
        images_per_class=args.images_per_class,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    expected_images = len(selected_indices)
    if expected_images == 0:
        raise ValueError("The selected split is empty")

    features, payload, resolved_embedding_key = load_embedding_payload(
        args.generated_embeddings,
        embedding_key=embedding_key,
        text_feature_key=text_feature_key,
    )
    if len(features) == len(records):
        validate_embedding_image_order(
            features,
            payload,
            [record["image"] for record in records],
        )
    features = aggregate_embedding_trials(
        features,
        expected_count=expected_images,
        trials_per_image=args.trials_per_image,
        trial_aggregate=args.trial_aggregate,
    )
    if args.max_samples:
        selected_indices = selected_indices[: args.max_samples]
        features = features[: args.max_samples]

    projector = projector_from_checkpoint(checkpoint)
    if projector.input_dim != features.shape[-1]:
        raise ValueError(
            "Embedding dimension does not match the checkpoint: "
            f"{features.shape[-1]} vs projector input {projector.input_dim}"
        )

    model_args = argparse.Namespace(
        model=model_name,
        model_type=model_type,
        local_files_only=args.local_files_only,
        dtype=dtype,
        gradient_checkpointing=False,
    )
    tokenizer, model = load_tokenizer_and_model(model_args)
    device = resolve_device(args.device, require_cuda=False)
    if device.type != "cuda":
        print(
            "Warning: decoding on CPU will be extremely slow.",
            flush=True,
        )
    model.to(device)
    projector = projector.to(device)
    projector.eval()

    embedding_layer = model.get_input_embeddings()
    if embedding_layer is None:
        raise RuntimeError("The LLM has no input embedding layer")
    if int(embedding_layer.embedding_dim) != projector.output_dim:
        raise ValueError(
            "Projector output dimension does not match the loaded LLM: "
            f"{projector.output_dim} vs {embedding_layer.embedding_dim}"
        )
    prompt_ids = build_prompt_ids(tokenizer, prompt, device)

    loader = DataLoader(
        TensorDataset(features),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    predictions: List[str] = []
    for batch_index, (batch_features,) in enumerate(loader, 1):
        generated = generate_captions(
            projector,
            tokenizer,
            model,
            batch_features,
            prompt_ids,
            device,
            args.max_new_tokens,
        )
        predictions.extend(prediction.strip() for prediction in generated)
        print(
            f"Decode: {batch_index}/{len(loader)} batches",
            flush=True,
        )

    if len(predictions) != len(selected_indices):
        raise RuntimeError(
            "Generated caption count mismatch: "
            f"{len(predictions)} vs {len(selected_indices)}"
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for record_index, prediction in zip(selected_indices, predictions):
            record = records[record_index]
            references = reference_texts(record, caption_key=caption_key)
            file.write(
                json.dumps(
                    {
                        "index": record_index,
                        "image": record["image"],
                        "class": record.get("class"),
                        "reference": caption_text(record, caption_key),
                        "references": references,
                        "prediction": prediction,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(
        json.dumps(
            {
                "samples": len(predictions),
                "checkpoint": str(args.checkpoint),
                "embeddings": str(args.generated_embeddings),
                "embedding_key": resolved_embedding_key,
                "output": str(output_path),
            },
            indent=2,
        )
    )

if __name__ == "__main__":
    main()
