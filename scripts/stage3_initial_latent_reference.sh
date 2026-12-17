#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EMDIT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
LATENT_DIR="${ROOT}/stage3_reconstruction/initial_latent_prediction"
SUBJECT="${SUBJECT:-8}"
SUBJECT_TAG="$(printf 'sub-%02d' "${SUBJECT}")"
RUN_DIR="${RUN_DIR:-${LATENT_DIR}/runs/sdxl_turbo_${SUBJECT_TAG}}"
LATENT_OUTPUT_DIR="${LATENT_OUTPUT_DIR:-${RUN_DIR}/predictions_test}"

export PYTHON="${PYTHON:-${PYTHON_BIN:-python}}"
export SUBJECT
export EEG_FILE="${EEG_FILE:-${LATENT_DIR}/data/${SUBJECT_TAG}/preprocessed_eeg_test.npy}"
export MODEL_DIR="${MODEL_DIR:-${RUN_DIR}/model}"
export OUTPUT_DIR="${OUTPUT_DIR:-${LATENT_OUTPUT_DIR}}"

cd "${LATENT_DIR}"
bash run_inference.sh --repetitions "${REPETITIONS:-80}" "$@"
