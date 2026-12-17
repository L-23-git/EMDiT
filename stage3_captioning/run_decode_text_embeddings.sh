#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the trained best.pt}"
GENERATED_EMBEDDINGS="${GENERATED_EMBEDDINGS:?Set GENERATED_EMBEDDINGS to the embedding .pt}"
CAPTIONS="${CAPTIONS:-${DATA_ROOT}/captions/qwen/test_images_qwen_object_captions.jsonl}"
CAPTION_KEY="${CAPTION_KEY:-object}"
TEXT_FEATURE_KEY="${TEXT_FEATURE_KEY:-object}"
EMBEDDING_KEY="${EMBEDDING_KEY:-auto}"

QWEN_MODEL="${QWEN_MODEL:-${DATA_ROOT}/model/Qwen2.5-VL-7B-Instruct}"
MODEL_TYPE="${MODEL_TYPE:-qwen2_5_vl}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-bf16}"

SPLIT_LEVEL="${SPLIT_LEVEL:-test}"
TRIALS_PER_IMAGE="${TRIALS_PER_IMAGE:-1}"
TRIAL_AGGREGATE="${TRIAL_AGGREGATE:-mean}"
IMAGES_PER_CLASS="${IMAGES_PER_CLASS:-10}"
VAL_RATIO="${VAL_RATIO:-0.1}"
SEED="${SEED:-42}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
OUTPUT_DIR="${OUTPUT_DIR:-${DATA_ROOT}/outputs/text_decoder_umbrae_v2_predictions}"
OUTPUT="${OUTPUT:-${OUTPUT_DIR}/predictions.jsonl}"

extra_args=()
if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
  extra_args+=(--local-files-only)
fi

mkdir -p "$(dirname "${OUTPUT}")"

"${PYTHON_BIN}" -u "${SCRIPT_DIR}/decode_text_embeddings.py" \
  --checkpoint "${CHECKPOINT}" \
  --generated-embeddings "${GENERATED_EMBEDDINGS}" \
  --captions "${CAPTIONS}" \
  --caption-key "${CAPTION_KEY}" \
  --text-feature-key "${TEXT_FEATURE_KEY}" \
  --embedding-key "${EMBEDDING_KEY}" \
  --split-level "${SPLIT_LEVEL}" \
  --trials-per-image "${TRIALS_PER_IMAGE}" \
  --trial-aggregate "${TRIAL_AGGREGATE}" \
  --images-per-class "${IMAGES_PER_CLASS}" \
  --val-ratio "${VAL_RATIO}" \
  --seed "${SEED}" \
  --max-samples "${MAX_SAMPLES}" \
  --model "${QWEN_MODEL}" \
  --model-type "${MODEL_TYPE}" \
  "${extra_args[@]}" \
  --device "${DEVICE}" \
  --dtype "${DTYPE}" \
  --batch-size "${BATCH_SIZE}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --output "${OUTPUT}"

echo "Predictions: ${OUTPUT}"
