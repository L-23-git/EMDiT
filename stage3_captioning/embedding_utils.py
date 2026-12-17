#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

EMBEDDING_KEYS = (
    "text_embeddings",
    "embeddings",
    "text_features",
    "features",
    "text",
)
IMAGE_KEYS = ("image", "images", "image_paths", "image_names", "filenames")

def torch_load(path: str | Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")

def _tensor_candidates(payload: Dict[str, Any]) -> List[Tuple[str, torch.Tensor]]:
    return [
        (str(key), value)
        for key, value in payload.items()
        if isinstance(value, torch.Tensor) and value.ndim >= 2
    ]

def _select_embedding_key(
    payload: Dict[str, Any],
    embedding_key: str,
    text_feature_key: str,
) -> Tuple[str, torch.Tensor]:
    candidates = _tensor_candidates(payload)
    candidate_map = dict(candidates)
    if embedding_key != "auto":
        if embedding_key not in candidate_map:
            raise ValueError(
                f"Embedding key {embedding_key!r} not found; "
                f"available tensors={sorted(candidate_map)}"
            )
        return embedding_key, candidate_map[embedding_key]

    preferred = [
        f"text_{text_feature_key}",
        text_feature_key,
        *EMBEDDING_KEYS,
    ]
    for key in preferred:
        if key in candidate_map:
            return key, candidate_map[key]

    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        "Cannot choose a text embedding tensor automatically. "
        f"Available tensors={sorted(candidate_map)}; pass --embedding-key."
    )

def load_embedding_payload(
    path: str | Path,
    embedding_key: str = "auto",
    text_feature_key: str = "object",
) -> Tuple[torch.Tensor, Dict[str, Any], str]:
    payload = torch_load(path)
    if isinstance(payload, torch.Tensor):
        tensor = payload
        key = "<direct_tensor>"
        metadata: Dict[str, Any] = {}
    elif isinstance(payload, dict):
        key, tensor = _select_embedding_key(
            payload,
            embedding_key,
            text_feature_key,
        )
        metadata = payload
    else:
        raise TypeError(
            f"Expected a tensor or a tensor dictionary in {path}, "
            f"got {type(payload).__name__}"
        )

    if tensor.ndim == 3 and tensor.shape[1] == 1:
        tensor = tensor[:, 0]
    if tensor.ndim not in (2, 3):
        raise ValueError(
            f"Expected embeddings shaped [N,D] or [N,T,D], "
            f"got {tuple(tensor.shape)} from {path}"
        )
    if not tensor.is_floating_point():
        tensor = tensor.float()
    return tensor.contiguous(), metadata, key

def payload_image_names(payload: Dict[str, Any]) -> Optional[List[str]]:
    for key in IMAGE_KEYS:
        value = payload.get(key)
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value]
        if isinstance(value, torch.Tensor) and value.ndim == 1:
            return [str(item) for item in value.tolist()]
    return None

def validate_embedding_image_order(
    features: torch.Tensor,
    payload: Dict[str, Any],
    expected_images: Sequence[str],
) -> None:
    image_names = payload_image_names(payload)
    if not image_names:
        return
    if len(image_names) != len(features):
        return
    if len(expected_images) != len(image_names):
        return

    expected_basenames = [Path(name).name for name in expected_images]
    actual_basenames = [Path(name).name for name in image_names]
    if expected_basenames != actual_basenames:
        raise ValueError(
            "Embedding image metadata is not aligned with the caption file. "
            "Regenerate the embedding file in caption order."
        )

def aggregate_embedding_trials(
    features: torch.Tensor,
    expected_count: int,
    trials_per_image: int,
    trial_aggregate: str = "mean",
) -> torch.Tensor:
    if trials_per_image <= 0:
        raise ValueError("trials_per_image must be positive")

    if features.ndim == 3:
        if features.shape[0] != expected_count:
            raise ValueError(
                "3-D embeddings must have shape [images,trials,dim]; "
                f"got {tuple(features.shape)} for {expected_count} images"
            )
        if features.shape[1] != trials_per_image:
            if features.shape[1] == 1:
                return features[:, 0]
            raise ValueError(
                f"Embedding trial dimension is {features.shape[1]}, "
                f"but --trials-per-image is {trials_per_image}"
            )
        trials = features.float()
    elif features.ndim == 2:
        if len(features) == expected_count:
            return features.float()
        expected_with_trials = expected_count * trials_per_image
        if len(features) != expected_with_trials:
            raise ValueError(
                "Embedding count must equal images or images*trials: "
                f"got {len(features)}, expected {expected_count} or "
                f"{expected_with_trials}"
            )
        trials = features.view(
            expected_count,
            trials_per_image,
            features.shape[-1],
        ).float()
    else:
        raise ValueError(f"Unsupported embedding rank: {features.ndim}")

    if trial_aggregate == "first":
        return trials[:, 0]
    if trial_aggregate != "mean":
        raise ValueError("trial_aggregate must be 'mean' or 'first'")
    trials = F.normalize(trials, dim=-1)
    return F.normalize(trials.mean(dim=1), dim=-1)
