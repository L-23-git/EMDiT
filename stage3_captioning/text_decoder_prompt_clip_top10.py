#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from data_utils import (
    read_caption_records,
    require_files,
    resolve_image_path,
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
from umbrae_clip import (
    CLIP_SCORE_WEIGHT,
    CLIP_TEXT_PREFIX,
    _encode_images,
    _encode_texts,
    _normalize_rows,
)

DEFAULT_PROMPT = "Describe this <image> as simply as possible."

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Decode generated text embeddings with a custom prompt, score "
            "each caption by UMBRAE/BrainHub CLIP-S, and write a top-K file."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--generated-embeddings", required=True)
    parser.add_argument("--captions", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--caption-key", default="object")
    parser.add_argument("--text-feature-key", default="object")
    parser.add_argument("--embedding-key", default="auto")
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
    parser.add_argument("--clip-device", default="cuda:0")
    parser.add_argument("--clip-batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    if args.trials_per_image <= 0:
        parser.error("--trials-per-image must be positive")
    return args

def checkpoint_value(
    command_value: Optional[Any],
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

    checkpoint = load_checkpoint(args.checkpoint)
    model_name = checkpoint_value(
        args.model,
        checkpoint,
        "model",
        "/EMDiT/model/Qwen2.5-VL-7B-Instruct",
    )
    model_type = checkpoint_value(
        args.model_type,
        checkpoint,
        "model_type",
        "auto",
    )
    dtype = checkpoint_value(
        args.dtype,
        checkpoint,
        "dtype",
        "bf16",
    )

    records = read_caption_records(args.captions)
    selected_indices = select_indices(
        records,
        split_level=args.split_level,
        images_per_class=args.images_per_class,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    expected_count = len(selected_indices)
    if expected_count == 0:
        raise ValueError("The selected caption split is empty")

    features, payload, embedding_key = load_embedding_payload(
        args.generated_embeddings,
        embedding_key=args.embedding_key,
        text_feature_key=args.text_feature_key,
    )
    if len(features) == len(records):
        validate_embedding_image_order(
            features,
            payload,
            [record["image"] for record in records],
        )
    features = aggregate_embedding_trials(
        features,
        expected_count=expected_count,
        trials_per_image=args.trials_per_image,
        trial_aggregate=args.trial_aggregate,
    )
    if args.max_samples:
        selected_indices = selected_indices[: args.max_samples]
        features = features[: args.max_samples]

    projector = projector_from_checkpoint(checkpoint)
    if projector.input_dim != features.shape[-1]:
        raise ValueError(
            "Embedding dimension does not match checkpoint: "
            f"{features.shape[-1]} vs {projector.input_dim}"
        )

    model_args = Namespace(
        model=model_name,
        model_type=model_type,
        local_files_only=args.local_files_only,
        dtype=dtype,
        gradient_checkpointing=False,
    )
    tokenizer, model = load_tokenizer_and_model(model_args)
    generation_device = resolve_device(args.device, require_cuda=False)
    model.to(generation_device)
    projector = projector.to(generation_device)
    projector.eval()

    embedding_layer = model.get_input_embeddings()
    if embedding_layer is None:
        raise RuntimeError("The LLM has no input embedding layer")
    if int(embedding_layer.embedding_dim) != projector.output_dim:
        raise ValueError(
            "Projector output dimension does not match the LLM: "
            f"{projector.output_dim} vs {embedding_layer.embedding_dim}"
        )
    prompt_ids = build_prompt_ids(
        tokenizer,
        args.prompt,
        generation_device,
    )

    loader = DataLoader(
        TensorDataset(features),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=generation_device.type == "cuda",
    )
    predictions: List[str] = []
    for batch_index, (batch_features,) in enumerate(loader, 1):
        generated = generate_captions(
            projector,
            tokenizer,
            model,
            batch_features,
            prompt_ids,
            generation_device,
            args.max_new_tokens,
        )
        predictions.extend(text.strip() for text in generated)
        print(
            f"Decode: {batch_index}/{len(loader)} batches",
            flush=True,
        )

    if len(predictions) != len(selected_indices):
        raise RuntimeError(
            f"Prediction count mismatch: {len(predictions)} vs {len(selected_indices)}"
        )

    image_paths = [
        resolve_image_path(records[index]["image"], args.image_root)
        for index in selected_indices
    ]
    missing_images = [str(path) for path in image_paths if not path.is_file()]
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} CLIP images are missing. Examples:\n"
            + "\n".join(missing_images[:10])
        )

    del model, tokenizer, projector
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    try:
        import clip
    except ImportError as error:
        raise RuntimeError(
            "CLIP-S requires the OpenAI CLIP package."
        ) from error

    clip_device = args.clip_device
    if clip_device.startswith("cuda") and not torch.cuda.is_available():
        clip_device = "cpu"
    clip_model, _ = clip.load(
        "ViT-B/32",
        device=clip_device,
        jit=False,
    )
    clip_model.eval()

    candidate_features = _normalize_rows(
        _encode_texts(
            clip_model,
            predictions,
            clip_device,
            args.clip_batch_size,
        )
    )
    image_features = _normalize_rows(
        _encode_images(
            clip_model,
            image_paths,
            clip_device,
            args.clip_batch_size,
        )
    )
    clip_scores = (
        100.0
        * CLIP_SCORE_WEIGHT
        * np.clip(
            np.sum(
                image_features * candidate_features,
                axis=1,
            ),
            0,
            None,
        )
    )

    ranked = sorted(
        zip(selected_indices, predictions, image_paths, clip_scores),
        key=lambda item: (-float(item[3]), item[0]),
    )
    top_k = ranked[: args.top_k]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        file.write(f"Prompt: {args.prompt}\n")
        file.write(
            f"CLIP metric: CLIP-S, {CLIP_TEXT_PREFIX.strip()}, "
            f"weight={CLIP_SCORE_WEIGHT}\n"
        )
        file.write(f"Samples: {len(predictions)}\n")
        file.write(f"Top-K: {len(top_k)}\n\n")
        for rank, (index, prediction, image_path, score) in enumerate(
            top_k,
            1,
        ):
            record = records[index]
            file.write(
                f"Rank {rank:02d}\t"
                f"CLIP-S={float(score):.4f}\t"
                f"index={index}\t"
                f"image={record['image']}\n"
            )
            file.write(f"Prediction: {prediction}\n")
            file.write(f"CLIP image: {image_path}\n\n")

    summary = {
        "output": str(output_path),
        "prompt": args.prompt,
        "samples": len(predictions),
        "embedding_key": embedding_key,
        "clip_model": "ViT-B/32",
        "clip_text_prefix": CLIP_TEXT_PREFIX.strip(),
        "clip_score_weight": CLIP_SCORE_WEIGHT,
        "top_k": len(top_k),
    }
    print(json.dumps(summary, indent=2))
    print(f"Saved: {output_path}")

if __name__ == "__main__":
    main()
