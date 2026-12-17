#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

PYTHON="${PYTHON:-python}"
SUBJECT="${SUBJECT:-8}"
SUBJECT_TAG="$(printf 'sub-%02d' "${SUBJECT}")"

EEG_FILE="${EEG_FILE:?Set EEG_FILE to the preprocessed inference EEG .npy}"
MODEL_DIR="${MODEL_DIR:-${SCRIPT_DIR}/runs/sdxl_turbo_${SUBJECT_TAG}/model}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/runs/sdxl_turbo_${SUBJECT_TAG}/predictions}"

"${PYTHON}" "${SCRIPT_DIR}/src/predict_latent.py" \
  --eeg-file "${EEG_FILE}" \
  --model-dir "${MODEL_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"

echo "Inference complete: ${OUTPUT_DIR}"
