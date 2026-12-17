#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from data_utils import (
    image_basename,
    read_caption_records,
    reference_texts,
    require_files,
    resolve_image_path,
    select_indices,
)

UMBRAE_METRICS = (
    "BLEU1",
    "BLEU2",
    "BLEU3",
    "BLEU4",
    "METEOR",
    "ROUGE",
    "CIDEr",
    "SPICE",
    "CLIP-S",
    "RefCLIP-S",
)
PROTOCOL_NAME = "UMBRAE ECCV 2024 / BrainHub captioning"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute BLEU1-4, METEOR, ROUGE, CIDEr, SPICE, CLIP-S, "
            "and RefCLIP-S with the UMBRAE/BrainHub definitions."
        )
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--captions", required=True)
    parser.add_argument("--caption-key", default="object")
    parser.add_argument(
        "--reference-keys",
        nargs="+",
        default=None,
        help=(
            "Use multiple caption fields as separate references, for example "
            "--reference-keys object scene detail."
        ),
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
        default=None,
        help="Root directory used to resolve image paths for CLIP-S.",
    )
    parser.add_argument("--clip-device", default="cuda:0")
    parser.add_argument("--clip-batch-size", type=int, default=32)
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument("--skip-meteor", action="store_true")
    parser.add_argument("--skip-spice", action="store_true")
    parser.add_argument(
        "--output",
        default=None,
        help="Defaults to <predictions-dir>/caption_metrics_umbrae10.json.",
    )
    return parser.parse_args()

def _read_json_or_jsonl(path: str | Path) -> Any:
    text = Path(path).read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Empty JSON file: {path}")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        records = []
        for line_number, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from error
        return records

def _prediction_text(record: Dict[str, Any], line_number: int) -> str:
    for key in ("prediction", "generated_caption", "caption", "text"):
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    raise ValueError(f"Prediction record {line_number} has no caption text")

def load_predictions(path: str | Path) -> List[Dict[str, Any]]:
    data = _read_json_or_jsonl(path)
    raw_records: List[Dict[str, Any]]
    if isinstance(data, list):
        raw_records = data
    elif isinstance(data, dict):
        if isinstance(data.get("records"), list):
            raw_records = data["records"]
        elif any(
            key in data
            for key in (
                "prediction",
                "generated_caption",
                "caption",
                "text",
            )
        ) and any(key in data for key in ("image", "image_name", "id")):
            raw_records = [data]
        else:
            raw_records = []
            for image, value in data.items():
                if isinstance(value, str):
                    raw_records.append({"image": image, "prediction": value})
                elif isinstance(value, dict):
                    record = dict(value)
                    record.setdefault("image", image)
                    raw_records.append(record)
                else:
                    raise TypeError(
                        f"Unsupported prediction value for {image}: "
                        f"{type(value).__name__}"
                    )
    else:
        raise TypeError("Prediction file must contain a list, JSONL, or mapping")

    predictions = []
    for line_number, record in enumerate(raw_records, 1):
        if not isinstance(record, dict):
            raise TypeError(f"Prediction record {line_number} must be an object")
        index = record.get("index")
        if index is not None:
            index = int(index)
        image = record.get(
            "image",
            record.get("image_name", record.get("id")),
        )
        predictions.append(
            {
                "index": index,
                "image": None if image is None else str(image),
                "prediction": _prediction_text(record, line_number),
                "raw": record,
            }
        )
    if not predictions:
        raise ValueError(f"No predictions found in {path}")
    return predictions

def align_predictions(
    prediction_records: Sequence[Dict[str, Any]],
    caption_records: Sequence[Dict[str, Any]],
    selected_indices: Sequence[int],
) -> List[Dict[str, Any]]:
    expected_indices = [int(index) for index in selected_indices]
    expected_set = set(expected_indices)

    indexed = {}
    for record in prediction_records:
        index = record.get("index")
        if index is None:
            indexed = {}
            break
        index = int(index)
        if index in indexed:
            raise ValueError(f"Duplicate prediction index: {index}")
        indexed[index] = record
    if indexed and expected_set.issubset(set(indexed)):
        return [indexed[index] for index in expected_indices]

    by_image = {}
    if all(record.get("image") for record in prediction_records):
        for record in prediction_records:
            key = image_basename(record["image"])
            if key in by_image:
                raise ValueError(f"Duplicate prediction image: {record['image']}")
            by_image[key] = record
        expected_keys = [
            image_basename(caption_records[index]["image"])
            for index in expected_indices
        ]
        if set(expected_keys).issubset(set(by_image)):
            return [by_image[key] for key in expected_keys]

    if len(prediction_records) != len(expected_indices):
        raise ValueError(
            "Cannot align predictions with the selected captions. "
            f"Prediction count={len(prediction_records)}, "
            f"selected caption count={len(expected_indices)}."
        )

    aligned = []
    for position, (prediction, caption_index) in enumerate(
        zip(prediction_records, expected_indices),
        1,
    ):
        prediction_index = prediction.get("index")
        if prediction_index is not None and int(prediction_index) != int(caption_index):
            raise ValueError(
                f"Prediction {position} has index {prediction_index}, "
                f"expected {caption_index}"
            )
        prediction_image = prediction.get("image")
        if prediction_image:
            expected_image = caption_records[caption_index]["image"]
            if image_basename(prediction_image) != image_basename(expected_image):
                raise ValueError(
                    f"Prediction {position} has image {prediction_image}, "
                    f"expected {expected_image}"
                )
        aligned.append(prediction)
    return aligned

def compute_coco_caption_metrics(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    include_meteor: bool = True,
    include_spice: bool = True,
) -> Dict[str, Any]:
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    except ImportError as error:
        raise RuntimeError(
            "UMBRAE caption metrics require pycocoevalcap==1.2. "
            "Install with: pip install pycocoevalcap==1.2"
        ) from error

    if len(predictions) != len(references):
        raise ValueError(
            "Prediction and reference counts do not match: "
            f"{len(predictions)} vs {len(references)}"
        )
    if not predictions:
        raise ValueError("Cannot compute COCO metrics on an empty set")
    if any(not reference_group for reference_group in references):
        raise ValueError("Every sample must have at least one reference")

    gts = {
        index: [{"caption": caption} for caption in reference_group]
        for index, reference_group in enumerate(references)
    }
    res = {
        index: [{"caption": prediction}] for index, prediction in enumerate(predictions)
    }
    tokenizer = PTBTokenizer()
    tokenized_gts = tokenizer.tokenize(gts)
    tokenized_res = tokenizer.tokenize(res)

    scorers = [
        (Bleu(4), "bleu"),
        (Rouge(), "rouge"),
        (Cider(), "cider"),
    ]
    if include_meteor:
        scorers.insert(1, (Meteor(), "meteor"))

    raw_scores = {}
    for scorer, name in scorers:
        try:
            score, _ = scorer.compute_score(tokenized_gts, tokenized_res)
        except Exception as error:
            raise RuntimeError(
                f"Failed to compute {name.upper()} with pycocoevalcap. "
                "METEOR and SPICE require a working Java runtime."
            ) from error
        raw_scores[name] = score
    if include_spice:
        score, _ = compute_spice_score(tokenized_gts, tokenized_res)
        raw_scores["spice"] = score

    result: Dict[str, Any] = {}
    for index, score in enumerate(raw_scores["bleu"], 1):
        result[f"BLEU{index}"] = float(100.0 * score)
    if "meteor" in raw_scores:
        result["METEOR"] = float(100.0 * raw_scores["meteor"])
    result["ROUGE"] = float(100.0 * raw_scores["rouge"])
    result["CIDEr"] = float(100.0 * raw_scores["cider"])
    if "spice" in raw_scores:
        result["SPICE"] = float(100.0 * raw_scores["spice"])
    return result

def _java_major_version(java_command: Sequence[str]) -> int:
    try:
        process = subprocess.run(
            [*java_command, "-version"],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "Java was not found. Install Java or set SPICE_JAVA_CMD."
        ) from error
    output = process.stderr or process.stdout
    match = re.search(r'version "(\d+)', output)
    if not match:
        raise RuntimeError(f"Unable to determine Java version: {output}")
    return int(match.group(1))

def compute_spice_score(
    gts: Dict[int, List[str]],
    res: Dict[int, List[str]],
) -> Tuple[float, List[Any]]:
    spec = importlib.util.find_spec("pycocoevalcap.spice")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("pycocoevalcap.spice is not installed")
    spice_dir = Path(list(spec.submodule_search_locations)[0])
    lib_dir = spice_dir / "lib"
    required = [
        spice_dir / "spice-1.0.jar",
        lib_dir / "stanford-corenlp-3.6.0.jar",
        lib_dir / "stanford-corenlp-3.6.0-models.jar",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Missing SPICE files: "
            + ", ".join(missing)
            + ". Install the SPICE dependencies locally before evaluation."
        )

    input_data = []
    for image_id in sorted(gts):
        hypotheses = res[image_id]
        references = gts[image_id]
        if not isinstance(hypotheses, list) or len(hypotheses) != 1:
            raise ValueError(f"SPICE requires one prediction for id {image_id}")
        if not isinstance(references, list) or not references:
            raise ValueError(f"SPICE requires references for id {image_id}")
        input_data.append(
            {
                "image_id": image_id,
                "test": hypotheses[0],
                "refs": references,
            }
        )

    java_command = shlex.split(os.environ.get("SPICE_JAVA_CMD", "java"))
    if not java_command:
        raise RuntimeError("SPICE_JAVA_CMD is empty")
    java_args = [
        *java_command,
        f"-Xmx{os.environ.get('SPICE_JAVA_XMX', '8G')}",
    ]
    if _java_major_version(java_command) >= 9:
        java_args.extend(
            [
                "--add-opens",
                "java.base/java.lang=ALL-UNNAMED",
                "--add-opens",
                "java.base/java.math=ALL-UNNAMED",
                "--add-opens",
                "java.base/java.util=ALL-UNNAMED",
                "--add-opens",
                "java.base/java.util.concurrent=ALL-UNNAMED",
                "--add-opens",
                "java.base/java.net=ALL-UNNAMED",
                "--add-opens",
                "java.base/java.text=ALL-UNNAMED",
            ]
        )

    with tempfile.TemporaryDirectory(prefix="umbrae_spice_") as temporary:
        temp_dir = Path(temporary)
        input_path = temp_dir / "input.json"
        output_path = temp_dir / "output.json"
        cache_dir = temp_dir / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        input_path.write_text(
            json.dumps(input_data, indent=2),
            encoding="utf-8",
        )
        command = java_args + [
            "-jar",
            "spice-1.0.jar",
            str(input_path),
            "-cache",
            str(cache_dir),
            "-out",
            str(output_path),
            "-subset",
            "-silent",
        ]
        process = subprocess.run(
            command,
            cwd=spice_dir,
            check=False,
            capture_output=True,
            text=True,
        )
        if process.returncode != 0:
            output = (process.stderr or process.stdout or "").strip()
            raise RuntimeError(
                "SPICE jar failed with exit code "
                f"{process.returncode}. Output:\n{output[-4000:]}"
            )
        results = json.loads(output_path.read_text(encoding="utf-8"))

    image_scores = {}
    spice_scores = []
    for item in results:
        image_scores[item["image_id"]] = item["scores"]
        value = item["scores"]["All"]["f"]
        spice_scores.append(float(value) if value is not None else float("nan"))
    average = sum(spice_scores) / len(spice_scores)
    return average, [image_scores[image_id] for image_id in sorted(gts)]

def reference_statistics(
    references: Sequence[Sequence[str]],
) -> Dict[str, float]:
    counts = [len(reference_group) for reference_group in references]
    return {
        "min": int(min(counts)),
        "max": int(max(counts)),
        "mean": float(sum(counts) / len(counts)),
    }

def validate_images(
    caption_records: Sequence[Dict[str, Any]],
    selected_indices: Sequence[int],
    image_root: Optional[str | Path],
) -> List[Path]:
    paths = [
        resolve_image_path(caption_records[index]["image"], image_root)
        for index in selected_indices
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(
            f"{len(missing)}/{len(paths)} CLIP images are missing. "
            f"Examples:\n{preview}\n"
            "Set --image-root to the directory containing the reference "
            "images, or pass --skip-clip for an incomplete metric report."
        )
    return paths

def main() -> None:
    args = parse_args()
    require_files(
        [
            ("predictions", args.predictions),
            ("captions", args.captions),
        ]
    )
    caption_records = read_caption_records(args.captions)
    selected_indices = select_indices(
        caption_records,
        split_level=args.split_level,
        images_per_class=args.images_per_class,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    prediction_records = load_predictions(args.predictions)
    aligned = align_predictions(
        prediction_records,
        caption_records,
        selected_indices,
    )
    predictions = [record["prediction"] for record in aligned]
    references = [
        reference_texts(
            caption_records[index],
            caption_key=args.caption_key,
            reference_keys=args.reference_keys,
        )
        for index in selected_indices
    ]

    result: Dict[str, Any] = {
        "Protocol": PROTOCOL_NAME,
        "MetricScale": "0-100",
        "Samples": len(predictions),
        "CaptionKey": args.caption_key,
        "ReferenceKeys": args.reference_keys,
        "ReferenceCount": reference_statistics(references),
    }
    result.update(
        compute_coco_caption_metrics(
            predictions,
            references,
            include_meteor=not args.skip_meteor,
            include_spice=not args.skip_spice,
        )
    )

    if not args.skip_clip:
        from umbrae_clip import compute_brainhub_clip_scores

        image_paths = validate_images(
            caption_records,
            selected_indices,
            args.image_root,
        )
        result.update(
            compute_brainhub_clip_scores(
                predictions,
                references,
                image_paths,
                device=args.clip_device,
                batch_size=args.clip_batch_size,
            )
        )

    missing_metrics = [metric for metric in UMBRAE_METRICS if metric not in result]
    result["MissingMetrics"] = missing_metrics
    result["ProtocolComplete"] = not missing_metrics

    output_path = (
        Path(args.output)
        if args.output
        else Path(args.predictions).parent / "caption_metrics_umbrae10.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    for metric in UMBRAE_METRICS:
        value = result.get(metric)
        if value is None:
            print(f"{metric}: SKIPPED")
        else:
            print(f"{metric}: {float(value):.4f}")
    print(f"Protocol complete: {result['ProtocolComplete']}")
    print(f"Saved: {output_path}")

if __name__ == "__main__":
    main()
