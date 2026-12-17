
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required file does not exist: {path}")
    return path

def load_eeg(path: Path) -> np.ndarray:
    loaded = np.load(path, allow_pickle=True)

    if loaded.dtype == object and loaded.shape == ():
        payload = loaded.item()
        if not isinstance(payload, dict):
            raise TypeError(f"{path}: expected a dictionary payload")
        if "preprocessed_eeg_data" not in payload:
            raise KeyError(
                f"{path}: missing key 'preprocessed_eeg_data'"
            )
        eeg = payload["preprocessed_eeg_data"]
    else:
        eeg = loaded

    eeg = np.asarray(eeg)
    if not np.issubdtype(eeg.dtype, np.number):
        raise TypeError(f"{path}: EEG array must be numeric")
    if eeg.ndim not in (3, 4):
        raise ValueError(
            f"{path}: expected (N, C, T) or (N, R, C, T), "
            f"got {eeg.shape}"
        )
    return eeg

def average_repetitions(
    eeg: np.ndarray,
    repetitions: int | None = None,
) -> np.ndarray:
    if eeg.ndim == 3:
        if repetitions is not None:
            raise ValueError(
                "repetitions cannot be selected from an already averaged array"
            )
        return eeg

    if repetitions is not None:
        if repetitions <= 0:
            raise ValueError("repetitions must be positive")
        if repetitions > eeg.shape[1]:
            raise ValueError(
                f"requested {repetitions} repetitions, "
                f"but only {eeg.shape[1]} are available"
            )
        eeg = eeg[:, :repetitions]

    return eeg.mean(axis=1)

def check_finite(array: np.ndarray, name: str) -> None:
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")

def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
