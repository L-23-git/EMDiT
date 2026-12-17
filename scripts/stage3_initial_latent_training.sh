#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EMDIT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
LATENT_DIR="${ROOT}/stage3_reconstruction/initial_latent_prediction"
SUBJECT="${SUBJECT:-8}"
SUBJECT_TAG="$(printf 'sub-%02d' "${SUBJECT}")"

export PYTHON="${PYTHON:-${PYTHON_BIN:-python}}"
export SUBJECT
export TRAIN_EEG="${TRAIN_EEG:-${LATENT_DIR}/data/${SUBJECT_TAG}/preprocessed_eeg_training.npy}"
export TRAIN_IMAGES="${TRAIN_IMAGES:-${LATENT_DIR}/data/thingseeg2_metadata/train_images.npy}"
export VAE_DIR="${VAE_DIR:-${ROOT}/model/sdxl-turbo-diffusers/vae}"
export RUN_DIR="${RUN_DIR:-${LATENT_DIR}/runs/sdxl_turbo_${SUBJECT_TAG}}"

cd "${LATENT_DIR}"
bash run_train.sh
