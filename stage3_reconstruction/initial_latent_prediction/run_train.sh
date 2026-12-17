#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

PYTHON="${PYTHON:-python}"
SUBJECT="${SUBJECT:-8}"
SUBJECT_TAG="$(printf 'sub-%02d' "${SUBJECT}")"
DATA_DIR="${DATA_DIR:-${SCRIPT_DIR}/data}"

TRAIN_EEG="${TRAIN_EEG:-${DATA_DIR}/${SUBJECT_TAG}/preprocessed_eeg_training.npy}"
TRAIN_IMAGES="${TRAIN_IMAGES:-${DATA_DIR}/train_images.npy}"
VAE_DIR="${VAE_DIR:-${REPO_ROOT}/model/sdxl-turbo-diffusers/vae}"
RUN_DIR="${RUN_DIR:-${SCRIPT_DIR}/runs/sdxl_turbo_${SUBJECT_TAG}}"

mkdir -p \
  "${RUN_DIR}/prepared_eeg" \
  "${RUN_DIR}/training_targets" \
  "${RUN_DIR}/model"

echo "Training subject: ${SUBJECT_TAG}"
echo "Training EEG:    ${TRAIN_EEG}"
echo "Training images: ${TRAIN_IMAGES}"
echo "Run directory:   ${RUN_DIR}"

"${PYTHON}" "${SCRIPT_DIR}/src/prepare_training_eeg.py" \
  --eeg-file "${TRAIN_EEG}" \
  --output-dir "${RUN_DIR}/prepared_eeg" \
  --subject-tag "${SUBJECT_TAG}"

"${PYTHON}" "${SCRIPT_DIR}/src/extract_training_latents.py" \
  --images "${TRAIN_IMAGES}" \
  --vae-dir "${VAE_DIR}" \
  --output-dir "${RUN_DIR}/training_targets" \
  --subject-tag "${SUBJECT_TAG}"

"${PYTHON}" "${SCRIPT_DIR}/src/train_ridge.py" \
  --eeg-features "${RUN_DIR}/prepared_eeg/train_eeg_features.npy" \
  --latents "${RUN_DIR}/training_targets/train_latents.npy" \
  --output-dir "${RUN_DIR}/model" \
  --subject-tag "${SUBJECT_TAG}"

cp "${RUN_DIR}/prepared_eeg/eeg_normalization.npz" "${RUN_DIR}/model/"

echo "Training complete: ${RUN_DIR}/model"
