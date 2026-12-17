#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from common import check_finite, require_file, write_json

ALPHA = 0.0

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg-features", type=Path, required=True)
    parser.add_argument("--latents", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject-tag", type=str, required=True)
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    features_path = require_file(args.eeg_features)
    latents_path = require_file(args.latents)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    features = np.load(features_path, mmap_mode="r")
    latents = np.load(latents_path, mmap_mode="r")

    if features.ndim != 2:
        raise ValueError(
            f"{features_path}: expected (N, F), got {features.shape}"
        )
    if latents.ndim != 4:
        raise ValueError(
            f"{latents_path}: expected (N, C, H, W), got {latents.shape}"
        )
    if len(features) != len(latents):
        raise ValueError(
            "EEG and latent sample counts do not match: "
            f"{len(features)} != {len(latents)}"
        )

    check_finite(features, "training EEG features")
    check_finite(latents, "training latents")

    targets = np.array(
        latents.reshape(len(latents), -1),
        dtype=np.float32,
        copy=True,
    )
    model = Ridge(
        alpha=ALPHA,
        fit_intercept=True,
        max_iter=50000,
    )
    model.fit(features, targets)

    coefficient = np.asarray(model.coef_, dtype=np.float32)
    intercept = np.asarray(model.intercept_, dtype=np.float32)

    model_path = args.output_dir / "ridge_model.npz"
    summary_path = args.output_dir / "training_summary.json"

    np.savez(
        model_path,
        coefficient=coefficient,
        intercept=intercept,
        alpha=np.array(ALPHA, dtype=np.float32),
        latent_shape=np.asarray(latents.shape[1:], dtype=np.int32),
    )

    summary = {
        "subject": args.subject_tag,
        "alpha": ALPHA,
        "alpha_policy": "fixed; no test-set tuning",
        "training_only": True,
        "inputs": {
            "eeg_features": str(features_path),
            "latents": str(latents_path),
        },
        "shapes": {
            "eeg_features": list(features.shape),
            "latents": list(latents.shape),
            "coefficient": list(coefficient.shape),
            "intercept": list(intercept.shape),
        },
        "output": {
            "model": str(model_path),
        },
    }
    write_json(summary_path, summary)

    print(
        json.dumps(
            {
                "model": str(model_path),
                "summary": str(summary_path),
                "alpha": ALPHA,
            }
        )
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
