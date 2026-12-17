#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EMDIT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SUBJECT_TAG="${SUBJECT_TAG:-sub-08}"
RUN_DIR="${RUN_DIR:-${ROOT}/stage3_reconstruction/initial_latent_prediction/runs/sdxl_turbo_${SUBJECT_TAG}}"
LATENT_OUTPUT_DIR="${LATENT_OUTPUT_DIR:-${RUN_DIR}/predictions_test}"
PREDICTED_EMBEDDING="${PREDICTED_EMBEDDING:-${EMBED_DIR:-${ROOT}/outputs/13_32/embedding_200}/eeg_to_image_image.pt}"
INITIAL_LATENTS="${INITIAL_LATENTS:-${LATENT_OUTPUT_DIR}/predicted_sdxl_turbo_latents.npy}"

env \
  PYTHON_BIN="${PYTHON_BIN}" \
  PYTHONUNBUFFERED=1 \
  RECONSTRUCTION_MODE="${RECONSTRUCTION_MODE:-initial_latent_ip_adapter}" \
  PREDICTED_EMBEDDING="${PREDICTED_EMBEDDING}" \
  INITIAL_LATENTS="${INITIAL_LATENTS}" \
  INITIAL_LATENTS_ARE_SCALED="${INITIAL_LATENTS_ARE_SCALED:-1}" \
  INITIAL_STRENGTH="${INITIAL_STRENGTH:-0.8}" \
  TEST_IMAGES="${TEST_IMAGES:-${ROOT}/dataset/images_set/test_images}" \
  SDXL_DIR="${SDXL_DIR:-${ROOT}/model/sdxl-turbo-diffusers}" \
  IP_ADAPTER_DIR="${IP_ADAPTER_DIR:-${ROOT}/model/ip-adapter}" \
  OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/reconstruction/images}" \
  METRIC_DIR="${METRIC_DIR:-${ROOT}/outputs/reconstruction/metrics}" \
  NUM_PER_CLASS="${NUM_PER_CLASS:-3}" \
  EVAL_ROUNDS="${EVAL_ROUNDS:-3}" \
  BATCH_SIZE="${BATCH_SIZE:-2}" \
  SDXL_STEPS="${SDXL_STEPS:-4}" \
  IP_ADAPTER_SCALE="${IP_ADAPTER_SCALE:-2.5}" \
  SDXL_GUIDANCE_SCALE="${SDXL_GUIDANCE_SCALE:-0.0}" \
  FEATURE_BATCH_SIZE="${FEATURE_BATCH_SIZE:-32}" \
  SEED="${SEED:-42}" \
  DEVICE="${DEVICE:-cuda:0}" \
  bash "${ROOT}/stage3_reconstruction/run_reconstruction.sh" all
