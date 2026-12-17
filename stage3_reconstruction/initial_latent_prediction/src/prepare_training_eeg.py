#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import (
    average_repetitions,
    check_finite,
    load_eeg,
    require_file,
    write_json,
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject-tag", type=str, required=True)
    parser.add_argument("--drop-initial-points", type=int, default=20)
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    if args.drop_initial_points < 0:
        raise ValueError("drop-initial-points must be non-negative")

    eeg_path = require_file(args.eeg_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    eeg = load_eeg(eeg_path)
    averaged = average_repetitions(eeg)
    check_finite(averaged, "training EEG")

    if averaged.shape[-1] <= args.drop_initial_points:
        raise ValueError(
            "drop-initial-points must be smaller than the time dimension"
        )

    features = averaged[:, :, args.drop_initial_points:]
    features = features.reshape(len(features), -1).astype(
        np.float64,
        copy=False,
    )
    check_finite(features, "flattened training EEG features")

    feature_mean = features.mean(axis=0, dtype=np.float64)
    feature_scale = features.std(
        axis=0,
        ddof=1,
        dtype=np.float64,
    )
    zero_scale = int(np.count_nonzero(feature_scale == 0.0))
    if zero_scale:
        raise ValueError(
            f"training EEG has {zero_scale} zero-variance features"
        )

    normalized = (features - feature_mean) / feature_scale

    feature_path = args.output_dir / "train_eeg_features.npy"
    normalization_path = args.output_dir / "eeg_normalization.npz"
    summary_path = args.output_dir / "train_eeg_summary.json"

    np.save(feature_path, normalized)
    np.savez_compressed(
        normalization_path,
        mean=feature_mean,
        scale=feature_scale,
        drop_initial_points=np.array(
            args.drop_initial_points,
            dtype=np.int32,
        ),
    )

    summary = {
        "source_eeg": str(eeg_path),
        "subject": args.subject_tag,
        "input_shape": list(eeg.shape),
        "averaged_shape": list(averaged.shape),
        "feature_shape": list(normalized.shape),
        "drop_initial_points": args.drop_initial_points,
        "normalization_fit_data": "training EEG only",
        "zero_variance_features": zero_scale,
        "outputs": {
            "train_eeg_features": str(feature_path),
            "eeg_normalization": str(normalization_path),
        },
    }
    write_json(summary_path, summary)

    print(
        json.dumps(
            {
                "features": list(normalized.shape),
                "summary": str(summary_path),
            }
        )
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
