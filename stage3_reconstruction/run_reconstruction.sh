#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
ACTION="${1:-all}"
PYTHON_BIN="${PYTHON_BIN:-python}"

RECONSTRUCTION_MODE="${RECONSTRUCTION_MODE:-ip_adapter}"
PREDICTED_EMBEDDING="${PREDICTED_EMBEDDING:-}"
TEST_IMAGES="${TEST_IMAGES:-${REPO_ROOT}/dataset/images_set/test_images}"
SDXL_DIR="${SDXL_DIR:-${REPO_ROOT}/model/sdxl-turbo-diffusers}"
IP_ADAPTER_DIR="${IP_ADAPTER_DIR:-${REPO_ROOT}/model/ip-adapter}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/image_reconstruction}"
METRIC_DIR="${METRIC_DIR:-${OUTPUT_DIR}_metrics}"

NUM_PER_CLASS="${NUM_PER_CLASS:-1}"
BATCH_SIZE="${BATCH_SIZE:-2}"
SDXL_STEPS="${SDXL_STEPS:-4}"
IP_ADAPTER_SCALE="${IP_ADAPTER_SCALE:-2.5}"
SDXL_GUIDANCE_SCALE="${SDXL_GUIDANCE_SCALE:-0.0}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda:0}"
FEATURE_BATCH_SIZE="${FEATURE_BATCH_SIZE:-32}"
EVAL_ROUNDS="${EVAL_ROUNDS:-${NUM_PER_CLASS}}"

INITIAL_LATENTS="${INITIAL_LATENTS:-}"
INITIAL_LATENT_KEY="${INITIAL_LATENT_KEY:-image_latent}"
INITIAL_LATENTS_ARE_SCALED="${INITIAL_LATENTS_ARE_SCALED:-0}"
INITIAL_STRENGTH="${INITIAL_STRENGTH:-0.5}"
PROMPT="${PROMPT:-}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:-}"
CPU_OFFLOAD="${CPU_OFFLOAD:-0}"

if [[ -z "${PREDICTED_EMBEDDING}" ]]; then
  echo "PREDICTED_EMBEDDING is required" >&2
  exit 2
fi
if [[ ! -f "${PREDICTED_EMBEDDING}" ]]; then
  echo "Missing image embedding file: ${PREDICTED_EMBEDDING}" >&2
  exit 2
fi

GENERATION_ARGS=(
  --image-embeddings "${PREDICTED_EMBEDDING}"
  --test-images "${TEST_IMAGES}"
  --sdxl "${SDXL_DIR}"
  --ip-adapter "${IP_ADAPTER_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --num-per-class "${NUM_PER_CLASS}"
  --batch-size "${BATCH_SIZE}"
  --sdxl-steps "${SDXL_STEPS}"
  --ip-adapter-scale "${IP_ADAPTER_SCALE}"
  --guidance-scale "${SDXL_GUIDANCE_SCALE}"
  --prompt "${PROMPT}"
  --negative-prompt "${NEGATIVE_PROMPT}"
  --seed "${SEED}"
  --device "${DEVICE}"
)

if [[ "${CPU_OFFLOAD}" == "1" ]]; then
  GENERATION_ARGS+=(--cpu-offload)
fi

case "${RECONSTRUCTION_MODE}" in
  ip_adapter)
    ;;
  initial_latent_ip_adapter)
    if [[ -z "${INITIAL_LATENTS}" ]]; then
      echo "INITIAL_LATENTS is required in initial_latent_ip_adapter mode" >&2
      exit 2
    fi
    if [[ ! -f "${INITIAL_LATENTS}" ]]; then
      echo "Missing initial latent file: ${INITIAL_LATENTS}" >&2
      exit 2
    fi
    GENERATION_ARGS+=(
      --initial-latents "${INITIAL_LATENTS}"
      --initial-latent-key "${INITIAL_LATENT_KEY}"
      --initial-strength "${INITIAL_STRENGTH}"
    )
    if [[ "${INITIAL_LATENTS_ARE_SCALED}" == "1" ]]; then
      GENERATION_ARGS+=(--initial-latents-are-scaled)
    fi
    ;;
  *)
    echo "RECONSTRUCTION_MODE must be ip_adapter or initial_latent_ip_adapter" >&2
    exit 2
    ;;
esac

generate_images() {
  echo "Mode: ${RECONSTRUCTION_MODE}"
  echo "Embedding: ${PREDICTED_EMBEDDING}"
  echo "Output: ${OUTPUT_DIR}"
  if [[ "${RECONSTRUCTION_MODE}" == "initial_latent_ip_adapter" ]]; then
    echo "Initial latents: ${INITIAL_LATENTS}"
    echo "Initial strength: ${INITIAL_STRENGTH}"
    echo "Already scaled: ${INITIAL_LATENTS_ARE_SCALED}"
  fi
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/generation/generate_images.py" \
    "${GENERATION_ARGS[@]}"
}

evaluate_images() {
  local metric_root="${METRIC_DIR}/rounds"
  mkdir -p "${metric_root}"

  if (( EVAL_ROUNDS < 1 )); then
    echo "EVAL_ROUNDS must be at least 1" >&2
    exit 2
  fi
  if (( EVAL_ROUNDS > NUM_PER_CLASS )); then
    echo "EVAL_ROUNDS cannot exceed NUM_PER_CLASS" >&2
    exit 2
  fi

  for ((round = 0; round < EVAL_ROUNDS; round++)); do
    round_name=$(printf "round_%02d" "${round}")
    "${PYTHON_BIN}" -u "${SCRIPT_DIR}/evaluation/evaluate_metrics.py" \
      --test-images "${TEST_IMAGES}" \
      --generated "${OUTPUT_DIR}" \
      --output-dir "${metric_root}/${round_name}" \
      --generated-index "${round}" \
      --feature-batch-size "${FEATURE_BATCH_SIZE}" \
      --device "${DEVICE}"
  done

  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/evaluation/summarize_metrics.py" \
    --root "${metric_root}" \
    --output "${METRIC_DIR}/summary.csv"
}

case "${ACTION}" in
  generate)
    generate_images
    ;;
  evaluate)
    evaluate_images
    ;;
  all)
    generate_images
    evaluate_images
    ;;
  *)
    echo "Usage: $0 {generate|evaluate|all}" >&2
    exit 2
    ;;
esac
