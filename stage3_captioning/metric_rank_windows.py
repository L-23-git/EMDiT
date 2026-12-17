#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from data_utils import (
    read_caption_records,
    reference_texts,
    resolve_image_path,
    select_indices,
)
from evaluate_umbrae_caption import (
    align_predictions,
    compute_spice_score,
    load_predictions,
)

DEFAULT_WINDOWS = "1-4,41-44,81-84"
CLIP_SCORE_WEIGHT = 2.5

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rank existing predictions by one UMBRAE caption metric and "
            "write the requested 1-based rank windows."
        )
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--captions", required=True)
    parser.add_argument(
        "--metric",
        required=True,
        choices=(
            "clip_s",
            "refclip_s",
            "bleu1",
            "bleu2",
            "bleu3",
            "bleu4",
            "meteor",
            "rouge",
            "cider",
            "spice",
        ),
    )
    parser.add_argument(
        "--windows",
        default=DEFAULT_WINDOWS,
        help=f"Comma-separated rank windows in 1-based notation ({DEFAULT_WINDOWS}).",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--caption-key", default="object")
    parser.add_argument(
        "--reference-keys",
        nargs="+",
        default=None,
    )
    parser.add_argument(
        "--split-level",
        choices=("test", "class", "image"),
        default="test",
    )
    parser.add_argument("--images-per-class", type=int, default=10)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--image-root",
        default="/EMDiT/dataset/images_set/test_images",
    )
    parser.add_argument("--clip-device", default="cuda:0")
    parser.add_argument("--clip-batch-size", type=int, default=32)
    args = parser.parse_args()
    args.windows = parse_windows(args.windows)
    return args

def parse_windows(value: str) -> List[Tuple[int, int]]:
    windows = []
    for part in value.split(","):
        part = part.strip().replace("–", "-").replace("—", "-")
        if not part:
            continue
        if "-" not in part:
            raise ValueError(f"Invalid rank window: {part!r}")
        start_text, end_text = part.split("-", 1)
        start = int(start_text)
        end = int(end_text)
        if start < 1 or end < start:
            raise ValueError(f"Invalid rank window: {part!r}")
        windows.append((start, end))
    if not windows:
        raise ValueError("At least one rank window is required")
    return windows

def build_coco_inputs(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    gts = {
        index: [{"caption": caption} for caption in reference_group]
        for index, reference_group in enumerate(references)
    }
    res = {
        index: [{"caption": prediction}] for index, prediction in enumerate(predictions)
    }
    tokenizer = PTBTokenizer()
    return tokenizer.tokenize(gts), tokenizer.tokenize(res)

def score_coco_metric(
    metric: str,
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
) -> List[float]:
    gts, res = build_coco_inputs(predictions, references)

    if metric.startswith("bleu"):
        from pycocoevalcap.bleu.bleu import Bleu

        order = int(metric[-1])
        _, per_caption = Bleu(4).compute_score(gts, res)
        values = per_caption[order - 1]
        return [100.0 * float(value) for value in values]

    if metric == "meteor":
        from pycocoevalcap.meteor.meteor import Meteor

        _, values = Meteor().compute_score(gts, res)
        return [100.0 * float(value) for value in values]

    if metric == "rouge":
        from pycocoevalcap.rouge.rouge import Rouge

        _, values = Rouge().compute_score(gts, res)
        return [100.0 * float(value) for value in values]

    if metric == "cider":
        from pycocoevalcap.cider.cider import Cider

        _, values = Cider().compute_score(gts, res)
        return [100.0 * float(value) for value in values]

    if metric == "spice":
        _, per_caption = compute_spice_score(gts, res)
        values = []
        for scores in per_caption:
            value = scores["All"]["f"]
            values.append(100.0 * float(value) if value is not None else float("nan"))
        return values

    raise ValueError(f"Unsupported COCO metric: {metric}")

def score_clip_metric(
    metric: str,
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    image_paths: Sequence[Path],
    device: str,
    batch_size: int,
) -> List[float]:
    from umbrae_clip import _encode_images, _encode_texts, _normalize_rows

    try:
        import clip
    except ImportError as error:
        raise RuntimeError(
            "CLIP metrics require the OpenAI CLIP package."
        ) from error

    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            device = "cpu"

    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    candidate_features = _normalize_rows(
        _encode_texts(clip_model, predictions, device, batch_size)
    )
    image_features = _normalize_rows(
        _encode_images(clip_model, image_paths, device, batch_size)
    )
    image_scores = CLIP_SCORE_WEIGHT * np.clip(
        np.sum(image_features * candidate_features, axis=1),
        0,
        None,
    )
    if metric == "clip_s":
        return [100.0 * float(value) for value in image_scores]

    flattened_references = [
        caption for reference_group in references for caption in reference_group
    ]
    reference_features = _normalize_rows(
        _encode_texts(
            clip_model,
            flattened_references,
            device,
            batch_size,
        )
    )
    candidate_features = _normalize_rows(candidate_features)
    reference_features = _normalize_rows(reference_features)

    offsets = []
    offset = 0
    for reference_group in references:
        offsets.append((offset, offset + len(reference_group)))
        offset += len(reference_group)
    text_scores = np.asarray(
        [
            np.max(candidate_features[index].dot(reference_features[start:end].T))
            for index, (start, end) in enumerate(offsets)
        ]
    )
    denominator = image_scores + text_scores
    ref_scores = np.divide(
        2.0 * image_scores * text_scores,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return [100.0 * float(value) for value in ref_scores]

def main() -> None:
    args = parse_args()
    records = read_caption_records(args.captions)
    selected_indices = select_indices(
        records,
        split_level=args.split_level,
        images_per_class=args.images_per_class,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    prediction_records = load_predictions(args.predictions)
    aligned = align_predictions(
        prediction_records,
        records,
        selected_indices,
    )
    predictions = [record["prediction"] for record in aligned]
    references = [
        reference_texts(
            records[index],
            caption_key=args.caption_key,
            reference_keys=args.reference_keys,
        )
        for index in selected_indices
    ]

    if args.metric in ("clip_s", "refclip_s"):
        image_paths = [
            resolve_image_path(records[index]["image"], args.image_root)
            for index in selected_indices
        ]
        missing = [str(path) for path in image_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing CLIP images:\n" + "\n".join(missing[:10]))
        values = score_clip_metric(
            args.metric,
            predictions,
            references,
            image_paths,
            args.clip_device,
            args.clip_batch_size,
        )
    else:
        values = score_coco_metric(
            args.metric,
            predictions,
            references,
        )

    ranked = sorted(
        enumerate(
            zip(selected_indices, predictions, values),
            start=1,
        ),
        key=lambda item: (-item[1][2], item[1][0]),
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        file.write(f"Metric: {args.metric}\n")
        file.write("Direction: higher is better\n")
        file.write(f"Samples: {len(predictions)}\n")
        for start, end in args.windows:
            file.write(f"\n===== Ranks {start}-{end} =====\n")
            for rank in range(start, min(end, len(ranked)) + 1):
                record = ranked[rank - 1][1]
                index, prediction, score = record
                image = records[index]["image"]
                file.write(
                    f"#{rank}\t"
                    f"{args.metric}={float(score):.4f}\t"
                    f"index={index}\t"
                    f"image={image}\n"
                )
                file.write(f"Prediction: {prediction}\n")
    print(f"Saved: {output_path}")

if __name__ == "__main__":
    main()
