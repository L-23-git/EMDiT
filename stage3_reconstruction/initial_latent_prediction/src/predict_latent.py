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
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--repetitions",
        type=int,
        default=None,
        help="Use the first N repetitions; default uses all available.",
    )
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    eeg_path = require_file(args.eeg_file)
    model_path = require_file(args.model_dir / "ridge_model.npz")
    normalization_path = require_file(
        args.model_dir / "eeg_normalization.npz"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    eeg = load_eeg(eeg_path)
    averaged = average_repetitions(eeg, args.repetitions)
    check_finite(averaged, "inference EEG")

    normalization = np.load(normalization_path)
    mean = normalization["mean"]
    scale = normalization["scale"]
    drop_initial_points = int(normalization["drop_initial_points"])

    if averaged.shape[-1] <= drop_initial_points:
        raise ValueError(
            "drop_initial_points must be smaller than the time dimension"
        )

    features = averaged[:, :, drop_initial_points:]
    features = features.reshape(len(features), -1).astype(
        np.float64,
        copy=False,
    )
    if features.shape[1] != mean.shape[0]:
        raise ValueError(
            "inference EEG feature dimension does not match training: "
            f"{features.shape[1]} != {mean.shape[0]}"
        )

    normalized = ((features - mean) / scale).astype(np.float32)

    model = np.load(model_path)
    coefficient = model["coefficient"]
    intercept = model["intercept"]
    latent_shape = tuple(int(v) for v in model["latent_shape"])

    if coefficient.shape[1] != normalized.shape[1]:
        raise ValueError(
            "model coefficient feature dimension does not match inference EEG"
        )

    prediction = normalized @ coefficient.T + intercept
    prediction = prediction.astype(np.float32)
    check_finite(prediction, "predicted latent")

    output_shape = (len(prediction),) + latent_shape
    prediction = prediction.reshape(output_shape)

    output_path = args.output_dir / "predicted_sdxl_turbo_latents.npy"
    summary_path = args.output_dir / "prediction_summary.json"
    np.save(output_path, prediction)

    summary = {
        "input_eeg": str(eeg_path),
        "input_eeg_shape": list(eeg.shape),
        "averaged_eeg_shape": list(averaged.shape),
        "normalized_feature_shape": list(normalized.shape),
        "inference_inputs": ["eeg_only"],
        "images_required": False,
        "latent_postprocessing": "none",
        "repetitions_used": (
            args.repetitions
            if args.repetitions is not None
            else (
                eeg.shape[1]
                if eeg.ndim == 4
                else None
            )
        ),
        "drop_initial_points": drop_initial_points,
        "output_shape": list(prediction.shape),
        "output": str(output_path),
    }
    write_json(summary_path, summary)

    print(
        json.dumps(
            {
                "latents": str(output_path),
                "summary": str(summary_path),
                "shape": list(prediction.shape),
            }
        )
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

