#!/usr/bin/env python3

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-dir", required=True)
    parser.add_argument("--reconstructed-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--pairing",
        choices=("sorted", "filename", "class-index"),
        default="sorted",
        help=(
            "sorted pairs images after independent path sorting; "
            "filename requires identical relative paths; class-index pairs "
            "sorted original class directories with numeric reconstruction "
            "directories"
        ),
    )
    parser.add_argument("--generated-index", type=int, default=0)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-swav", action="store_true")
    parser.add_argument(
        "--evaluator",
        default=str(Path(__file__).with_name("evaluate_metrics.py")),
    )
    return parser.parse_args()

def collect_images(root, recursive):
    root = Path(root)
    iterator = root.rglob("*") if recursive else root.iterdir()
    files = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())

def build_pairs(
    original_dir,
    reconstructed_dir,
    pairing,
    recursive,
    generated_index,
):
    if pairing == "class-index":
        if generated_index < 0:
            raise ValueError("generated-index must be non-negative")
        original_root = Path(original_dir)
        reconstruction_root = Path(reconstructed_dir)
        original_classes = sorted(
            path
            for path in original_root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
        reconstruction_classes = sorted(
            (
                path
                for path in reconstruction_root.iterdir()
                if path.is_dir() and path.name.isdigit()
            ),
            key=lambda path: int(path.name),
        )
        if len(original_classes) != len(reconstruction_classes):
            raise ValueError(
                "Class directory count mismatch: "
                f"{len(original_classes)} != {len(reconstruction_classes)}"
            )

        pairs = []
        for index, (original_class, reconstruction_class) in enumerate(
            zip(original_classes, reconstruction_classes)
        ):
            original_files = sorted(
                path
                for path in original_class.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_SUFFIXES
            )
            reconstruction_files = sorted(
                (
                    path
                    for path in reconstruction_class.iterdir()
                    if path.is_file()
                    and path.suffix.lower() in IMAGE_SUFFIXES
                    and path.stem.isdigit()
                ),
                key=lambda path: (
                    0,
                    int(path.stem),
                    path.name,
                ),
            )
            if not original_files:
                raise FileNotFoundError(f"No image in {original_class}")
            if not reconstruction_files:
                raise FileNotFoundError(
                    f"No image in {reconstruction_class}"
                )
            if generated_index >= len(reconstruction_files):
                raise ValueError(
                    f"generated-index {generated_index} is out of range for "
                    f"{reconstruction_class}: "
                    f"{len(reconstruction_files)} image(s)"
                )
            pairs.append(
                (
                    original_files[0],
                    reconstruction_files[generated_index],
                )
            )
        return pairs

    originals = collect_images(original_dir, recursive)
    reconstructions = collect_images(reconstructed_dir, recursive)
    if not originals:
        raise FileNotFoundError(f"No images found in {original_dir}")
    if not reconstructions:
        raise FileNotFoundError(f"No images found in {reconstructed_dir}")

    if pairing == "sorted":
        if len(originals) != len(reconstructions):
            raise ValueError(
                "Image counts differ under sorted pairing: "
                f"{len(originals)} != {len(reconstructions)}"
            )
        return list(zip(originals, reconstructions))

    original_root = Path(original_dir)
    reconstruction_root = Path(reconstructed_dir)
    original_map = {
        path.relative_to(original_root).as_posix(): path
        for path in originals
    }
    reconstruction_map = {
        path.relative_to(reconstruction_root).as_posix(): path
        for path in reconstructions
    }
    if original_map.keys() != reconstruction_map.keys():
        missing = sorted(original_map.keys() - reconstruction_map.keys())
        extra = sorted(reconstruction_map.keys() - original_map.keys())
        raise ValueError(
            "Relative image paths do not match: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    return [
        (original_map[key], reconstruction_map[key])
        for key in sorted(original_map)
    ]

def link_or_copy(source, destination):
    try:
        os.symlink(source.resolve(), destination)
    except OSError:
        shutil.copy2(source, destination)

def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluator = Path(args.evaluator)
    if not evaluator.is_file():
        raise FileNotFoundError(f"Metric evaluator not found: {evaluator}")

    pairs = build_pairs(
        args.original_dir,
        args.reconstructed_dir,
        args.pairing,
        args.recursive,
        args.generated_index,
    )

    with tempfile.TemporaryDirectory(
        prefix="paired_metrics_",
        dir=output_dir,
    ) as temporary:
        temporary_root = Path(temporary)
        original_root = temporary_root / "original"
        reconstruction_root = temporary_root / "reconstructed"
        original_root.mkdir()
        reconstruction_root.mkdir()

        manifest = []
        for index, (original, reconstruction) in enumerate(pairs):
            class_name = f"{index:04d}"
            original_class = original_root / class_name
            reconstruction_class = reconstruction_root / class_name
            original_class.mkdir()
            reconstruction_class.mkdir()

            original_target = original_class / f"original{original.suffix.lower()}"
            reconstruction_target = (
                reconstruction_class
                / f"reconstruction{reconstruction.suffix.lower()}"
            )
            link_or_copy(original, original_target)
            link_or_copy(reconstruction, reconstruction_target)
            manifest.append(
                {
                    "index": index,
                    "original": str(original.resolve()),
                    "reconstruction": str(reconstruction.resolve()),
                }
            )

        (output_dir / "pairs.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

        command = [
            sys.executable,
            str(evaluator),
            "--test-images",
            str(original_root),
            "--generated",
            str(reconstruction_root),
            "--output-dir",
            str(output_dir),
            "--generated-index",
            "0",
            "--image-size",
            str(args.image_size),
            "--feature-batch-size",
            str(args.feature_batch_size),
            "--device",
            args.device,
        ]
        if args.skip_swav:
            command.append("--skip-swav")
        subprocess.run(command, check=True)

    print(f"Pairs: {len(pairs)}")
    print(f"Pairs manifest: {output_dir / 'pairs.json'}")
    print(f"Metrics: {output_dir / 'reconstruction_metrics.csv'}")

if __name__ == "__main__":
    main()
