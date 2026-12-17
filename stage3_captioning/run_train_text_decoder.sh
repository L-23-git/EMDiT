#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CAPTIONS="${CAPTIONS:-${DATA_ROOT}/captions/qwen/training_images_qwen_object_captions.jsonl}"
TEXT_EMBEDDINGS="${TEXT_EMBEDDINGS:-${DATA_ROOT}/captions/qwen/qwen_caption_text_features_object_train.pt}"
TEXT_FEATURE_KEY="${TEXT_FEATURE_KEY:-object}"
EMBEDDING_KEY="${EMBEDDING_KEY:-auto}"
CAPTION_KEY="${CAPTION_KEY:-object}"

QWEN_MODEL="${QWEN_MODEL:-${DATA_ROOT}/model/Qwen2.5-VL-7B-Instruct}"
MODEL_TYPE="${MODEL_TYPE:-qwen2_5_vl}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-bf16}"

OUTPUT_DIR="${OUTPUT_DIR:-${DATA_ROOT}/outputs/text_decoder_umbrae_v2}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"
LEARNING_RATE="${LEARNING_RATE:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
GRADIENT_ACCUMULATION="${GRADIENT_ACCUMULATION:-1}"
MAX_LENGTH="${MAX_LENGTH:-64}"
PREFIX_TOKENS="${PREFIX_TOKENS:-8}"
PROJECTION_HIDDEN="${PROJECTION_HIDDEN:-2048}"
IMAGES_PER_CLASS="${IMAGES_PER_CLASS:-10}"
VAL_RATIO="${VAL_RATIO:-0.1}"
SEED="${SEED:-42}"
LIMIT="${LIMIT:-0}"
MAX_VAL_SAMPLES="${MAX_VAL_SAMPLES:-0}"
SAVE_EVERY="${SAVE_EVERY:-1}"

extra_args=()
if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
  extra_args+=(--local-files-only)
fi

mkdir -p "${OUTPUT_DIR}"

"${PYTHON_BIN}" -u "${SCRIPT_DIR}/train_text_decoder.py" \
  --captions "${CAPTIONS}" \
  --text-embeddings "${TEXT_EMBEDDINGS}" \
  --text-feature-key "${TEXT_FEATURE_KEY}" \
  --embedding-key "${EMBEDDING_KEY}" \
  --caption-key "${CAPTION_KEY}" \
  --model "${QWEN_MODEL}" \
  --model-type "${MODEL_TYPE}" \
  "${extra_args[@]}" \
  --device "${DEVICE}" \
  --dtype "${DTYPE}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --eval-batch-size "${EVAL_BATCH_SIZE}" \
  --learning-rate "${LEARNING_RATE}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --gradient-accumulation "${GRADIENT_ACCUMULATION}" \
  --max-length "${MAX_LENGTH}" \
  --prefix-tokens "${PREFIX_TOKENS}" \
  --projection-hidden "${PROJECTION_HIDDEN}" \
  --images-per-class "${IMAGES_PER_CLASS}" \
  --val-ratio "${VAL_RATIO}" \
  --seed "${SEED}" \
  --limit "${LIMIT}" \
  --max-val-samples "${MAX_VAL_SAMPLES}" \
  --save-every "${SAVE_EVERY}" \
  --output-dir "${OUTPUT_DIR}"

echo "Decoder checkpoint: ${OUTPUT_DIR}/best.pt"
