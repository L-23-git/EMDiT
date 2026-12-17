#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EMDIT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
LATENT_DIR="${ROOT}/stage3_reconstruction/initial_latent_prediction"
SUBJECT="${SUBJECT:-8}"
SUBJECT_TAG="$(printf 'sub-%02d' "${SUBJECT}")"

export PYTHON="${PYTHON:-${PYTHON_BIN:-python}}"
export SUBJECT
export EEG_FILE="${EEG_FILE:-${LATENT_DIR}/data/${SUBJECT_TAG}/preprocessed_eeg_test.npy}"
export OUTPUT_DIR="${OUTPUT_DIR:-${LATENT_DIR}/runs/sdxl_turbo_${SUBJECT_TAG}/predictions_test}"

cd "${LATENT_DIR}"
bash run_inference.sh --repetitions "${REPETITIONS:-80}" "$@"
