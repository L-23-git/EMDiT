#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import numpy as np

CLIP_TEXT_PREFIX = "A photo depicts "
CLIP_SCORE_WEIGHT = 2.5
CLIP_IMAGE_SIZE = 224
NORM_MEAN = (0.48145466, 0.4578275, 0.40821073)
NORM_STD = (0.26862954, 0.26130258, 0.27577711)

def _image_transform():
    from PIL import Image
    from torchvision.transforms import (
        CenterCrop,
        Compose,
        Normalize,
        Resize,
        ToTensor,
    )

    interpolation = getattr(
        getattr(Image, "Resampling", Image),
        "BICUBIC",
    )
    return Compose(
        [
            Resize(CLIP_IMAGE_SIZE, interpolation=interpolation),
            CenterCrop(CLIP_IMAGE_SIZE),
            lambda image: image.convert("RGB"),
            ToTensor(),
            Normalize(NORM_MEAN, NORM_STD),
        ]
    )

def _normalize_rows(features: np.ndarray) -> np.ndarray:
    return features / np.sqrt(np.sum(features**2, axis=1, keepdims=True))

def _encode_texts(
    model,
    texts: Sequence[str],
    device: str,
    batch_size: int,
):
    import clip
    import torch

    features = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = [
                CLIP_TEXT_PREFIX + text for text in texts[start : start + batch_size]
            ]
            tokens = clip.tokenize(batch, truncate=True).to(device)
            encoded = model.encode_text(tokens)
            features.append(encoded.cpu().numpy())
    if not features:
        raise ValueError("Cannot encode an empty text sequence")
    return np.vstack(features)

def _encode_images(
    model,
    image_paths: Sequence[Path],
    device: str,
    batch_size: int,
):
    import torch
    from PIL import Image

    transform = _image_transform()
    features = []
    with torch.inference_mode():
        for start in range(0, len(image_paths), batch_size):
            image_batch = []
            for path in image_paths[start : start + batch_size]:
                with Image.open(path) as image:
                    image_batch.append(transform(image))
            images = torch.stack(image_batch).to(device)
            if device.startswith("cuda"):
                images = images.half()
            encoded = model.encode_image(images)
            features.append(encoded.cpu().numpy())
    if not features:
        raise ValueError("Cannot encode an empty image sequence")
    return np.vstack(features)

def compute_brainhub_clip_scores(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    image_paths: Sequence[Path],
    device: str = "cuda:0",
    batch_size: int = 32,
) -> Dict[str, float]:
    try:
        import clip
    except ImportError as error:
        raise RuntimeError(
            "CLIP-S requires the OpenAI CLIP package."
        ) from error

    if not (len(predictions) == len(references) == len(image_paths)):
        raise ValueError(
            "Prediction, reference, and image counts must match: "
            f"{len(predictions)}, {len(references)}, {len(image_paths)}"
        )
    if not predictions:
        raise ValueError("Cannot compute CLIP-S on an empty set")

    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()

    candidate_features = _normalize_rows(
        _encode_texts(clip_model, predictions, device, batch_size)
    )
    flattened_references = [
        reference for reference_group in references for reference in reference_group
    ]
    reference_features = _normalize_rows(
        _encode_texts(
            clip_model,
            flattened_references,
            device,
            batch_size,
        )
    )
    image_features = _normalize_rows(
        _encode_images(clip_model, image_paths, device, batch_size)
    )
    image_text_scores = CLIP_SCORE_WEIGHT * np.clip(
        np.sum(image_features * candidate_features, axis=1),
        0,
        None,
    )

    candidate_features = _normalize_rows(candidate_features)
    reference_features = _normalize_rows(reference_features)

    reference_offsets = []
    offset = 0
    for reference_group in references:
        reference_offsets.append((offset, offset + len(reference_group)))
        offset += len(reference_group)

    text_only_scores = np.asarray(
        [
            np.max(candidate_features[index].dot(reference_features[start:end].T))
            for index, (start, end) in enumerate(reference_offsets)
        ]
    )
    denominator = image_text_scores + text_only_scores
    ref_clip_scores = np.divide(
        2.0 * image_text_scores * text_only_scores,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )

    return {
        "CLIP-S": float(100.0 * np.mean(image_text_scores)),
        "RefCLIP-S": float(100.0 * np.mean(ref_clip_scores)),
        "CLIPScoreRaw": float(np.mean(image_text_scores)),
        "RefCLIPScoreRaw": float(np.mean(ref_clip_scores)),
        "RefCLIPScoreTextOnlyRaw": float(np.mean(text_only_scores)),
        "CLIPTextPrefix": CLIP_TEXT_PREFIX.strip(),
        "CLIPScoreWeight": CLIP_SCORE_WEIGHT,
        "CLIPModel": "ViT-B/32",
    }
