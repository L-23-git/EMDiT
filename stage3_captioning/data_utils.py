#!/usr/bin/env python3

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CAPTION_KEYS = ("full", "object", "scene", "detail")
IMAGE_KEYS = (
    "image",
    "image_name",
    "image_path",
    "filename",
    "file_name",
    "image_id",
    "id",
)

def _clean_text(value: Any) -> str:
    return str(value).strip()

def _first_value(record: Dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None

def _normalize_references(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        raise ValueError(
            "references must be a string or a list of strings, "
            f"got {type(value).__name__}"
        )
    references = [_clean_text(item) for item in values]
    return [item for item in references if item]

def normalize_caption_record(record: Dict[str, Any], index: int) -> Dict[str, Any]:
    if not isinstance(record, dict):
        raise TypeError(f"Caption record {index} must be an object")

    image_value = _first_value(record, IMAGE_KEYS)
    if image_value is None:
        raise ValueError(f"Caption record {index} has no image identifier")

    captions_value = record.get("captions")
    captions: Dict[str, str] = {}
    references: List[str] = []

    if isinstance(captions_value, dict):
        captions = {
            str(key): _clean_text(value)
            for key, value in captions_value.items()
            if value is not None and _clean_text(value)
        }
    elif isinstance(captions_value, (list, tuple)):
        references.extend(_normalize_references(captions_value))

    for key in CAPTION_KEYS:
        value = record.get(key)
        if value is not None and _clean_text(value):
            captions[key] = _clean_text(value)

    references.extend(
        _normalize_references(
            record.get("references", record.get("reference_captions"))
        )
    )
    references.extend(_normalize_references(record.get("reference")))
    references.extend(_normalize_references(record.get("caption")))

    deduplicated_references = []
    seen = set()
    for reference in references:
        if reference not in seen:
            seen.add(reference)
            deduplicated_references.append(reference)

    if not captions and not deduplicated_references:
        raise ValueError(f"Caption record {index} has no reference text")

    return {
        "index": index,
        "image": _clean_text(image_value),
        "class": record.get("class", record.get("class_id")),
        "captions": captions,
        "references": deduplicated_references,
        "raw": record,
    }

def _records_from_mapping(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    if isinstance(data.get("records"), list):
        return list(data["records"])
    if isinstance(data.get("data"), list):
        return list(data["data"])
    if any(key in data for key in IMAGE_KEYS) or "captions" in data:
        return [data]

    records = []
    for image_id, value in data.items():
        if isinstance(value, str):
            records.append({"image": image_id, "captions": {"full": value}})
        elif isinstance(value, (list, tuple)):
            records.append({"image": image_id, "references": value})
        elif isinstance(value, dict):
            record = dict(value)
            record.setdefault("image", image_id)
            records.append(record)
        else:
            raise TypeError(
                f"Unsupported caption value for image {image_id}: "
                f"{type(value).__name__}"
            )
    return records

def read_caption_records(path: str | Path) -> List[Dict[str, Any]]:
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Caption file is empty: {source}")

    raw_records: List[Dict[str, Any]]
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            raw_records = parsed
        elif isinstance(parsed, dict):
            raw_records = _records_from_mapping(parsed)
        else:
            raise TypeError(
                "Caption JSON must contain an object or a list, "
                f"got {type(parsed).__name__}"
            )
    except json.JSONDecodeError:
        raw_records = []
        for line_number, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw_records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {source}:{line_number}") from error

    return [
        normalize_caption_record(record, index)
        for index, record in enumerate(raw_records)
    ]

def caption_text(record: Dict[str, Any], caption_key: str = "object") -> str:
    captions = record["captions"]
    value = captions.get(caption_key)
    if value:
        return _clean_text(value)

    if caption_key != "full" and captions.get("full"):
        return _clean_text(captions["full"])

    for key in ("full", "object", "scene", "detail"):
        if captions.get(key):
            return _clean_text(captions[key])

    if record.get("references"):
        return _clean_text(record["references"][0])

    raise ValueError(f"No caption key {caption_key!r} for {record.get('image', '')}")

def reference_texts(
    record: Dict[str, Any],
    caption_key: str = "object",
    reference_keys: Optional[Sequence[str]] = None,
) -> List[str]:
    if record.get("references"):
        return list(record["references"])

    if reference_keys:
        references = []
        for key in reference_keys:
            value = record["captions"].get(key)
            if value:
                references.append(_clean_text(value))
        if references:
            return references
        raise ValueError(
            f"None of reference keys {list(reference_keys)} exist for "
            f"{record.get('image', '')}"
        )

    return [caption_text(record, caption_key)]

def split_indices(
    records: Sequence[Dict[str, Any]],
    images_per_class: int = 10,
    val_ratio: float = 0.1,
    seed: int = 42,
    split_level: str = "class",
) -> Tuple[List[int], List[int]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if not records:
        raise ValueError("Cannot split an empty caption dataset")

    try:
        import torch
    except ImportError:
        torch = None

    if split_level == "image":
        indices = list(range(len(records)))
        if torch is None:
            random.Random(seed).shuffle(indices)
            val_count = max(1, int(round(len(indices) * val_ratio)))
        else:
            generator = torch.Generator().manual_seed(seed)
            permutation = torch.randperm(
                len(indices),
                generator=generator,
            ).tolist()
            val_count = max(1, int(len(indices) * val_ratio))
            indices = permutation
        val_indices = indices[:val_count]
        if torch is None:
            val_indices = sorted(val_indices)
        val_set = set(val_indices)
        if torch is None:
            train_indices = [
                index for index in range(len(records)) if index not in val_set
            ]
        else:
            train_indices = indices[val_count:]
        return train_indices, val_indices

    if split_level != "class":
        raise ValueError(f"Unsupported split level: {split_level}")
    if images_per_class <= 0:
        raise ValueError("images_per_class must be positive")
    if len(records) % images_per_class:
        raise ValueError("The number of images must be divisible by images_per_class")

    contiguous_classes = True
    for start in range(0, len(records), images_per_class):
        class_values = {
            None if record.get("class") is None else str(record.get("class"))
            for record in records[start : start + images_per_class]
        }
        if len(class_values) > 1:
            contiguous_classes = False
            break

    num_classes = len(records) // images_per_class
    if num_classes < 2:
        raise ValueError("Class-level splitting requires at least two classes")

    def known_classes(indices: Sequence[int]) -> set[str]:
        return {
            str(records[index].get("class"))
            for index in indices
            if records[index].get("class") is not None
        }

    if torch is not None and contiguous_classes:
        generator = torch.Generator().manual_seed(seed)
        permutation = torch.randperm(
            num_classes,
            generator=generator,
        )
        val_class_count = max(1, int(num_classes * val_ratio))
        val_class_ids = permutation[:val_class_count]
        train_class_ids = permutation[val_class_count:]
        offsets = torch.arange(images_per_class)
        val_indices = (
            val_class_ids[:, None] * images_per_class + offsets[None]
        ).reshape(-1)
        train_indices = (
            train_class_ids[:, None] * images_per_class + offsets[None]
        ).reshape(-1)
        train_indices = train_indices.tolist()
        val_indices = val_indices.tolist()
        if not known_classes(train_indices) & known_classes(val_indices):
            return train_indices, val_indices

    groups: Dict[str, List[int]] = defaultdict(list)
    for index, record in enumerate(records):
        class_value = record.get("class")
        if class_value is None:
            class_value = index // images_per_class
        groups[str(class_value)].append(index)

    class_keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(class_keys)
    val_class_count = max(1, int(round(len(class_keys) * val_ratio)))
    val_class_count = min(val_class_count, max(1, len(class_keys) - 1))
    val_classes = set(class_keys[:val_class_count])

    train_indices = []
    val_indices = []
    for class_key in sorted(groups):
        destination = val_indices if class_key in val_classes else train_indices
        destination.extend(groups[class_key])
    if known_classes(train_indices) & known_classes(val_indices):
        raise RuntimeError("Class leakage detected in train/validation split")
    return sorted(train_indices), sorted(val_indices)

def select_indices(
    records: Sequence[Dict[str, Any]],
    split_level: str = "test",
    images_per_class: int = 10,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> List[int]:
    if split_level == "test":
        return list(range(len(records)))
    _, indices = split_indices(
        records,
        images_per_class=images_per_class,
        val_ratio=val_ratio,
        seed=seed,
        split_level=split_level,
    )
    return indices

def image_basename(value: str | Path) -> str:
    return Path(str(value)).name

def resolve_image_path(
    image_value: str | Path,
    image_root: Optional[str | Path] = None,
) -> Path:
    raw_path = Path(str(image_value)).expanduser()
    candidates = [raw_path]
    if image_root is not None:
        root = Path(image_root).expanduser()
        stems_and_names = [raw_path.name]
        stems_and_names.extend(
            f"{raw_path.stem}{suffix}" for suffix in (".png", ".jpg", ".jpeg", ".tiff")
        )
        for name in dict.fromkeys(stems_and_names):
            candidates.extend(
                [
                    root / name,
                    root / "test_images" / name,
                    root / "images" / name,
                ]
            )
        candidates.append(root / raw_path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]

def require_files(
    paths: Iterable[Tuple[str, str | Path]],
) -> None:
    missing = [
        f"{label}: {path}"
        for label, path in paths
        if not Path(path).expanduser().is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))
