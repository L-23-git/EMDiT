#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EMDIT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
CAPTIONS="${CAPTIONS:-${ROOT}/captions/qwen/training_images_qwen_object_captions.jsonl}"
TEXT_EMBEDDINGS="${TEXT_EMBEDDINGS:-${ROOT}/captions/qwen/qwen_caption_text_features_object_train.pt}"
QWEN_MODEL="${QWEN_MODEL:-${ROOT}/model/Qwen2.5-VL-7B-Instruct}"
ADAPTER_OUTPUT_DIR="${ADAPTER_OUTPUT_DIR:-${ROOT}/outputs/text_decoder}"

cd "${ROOT}/stage3_captioning"

"${PYTHON_BIN}" -u train_text_decoder.py \
  --captions "${CAPTIONS}" \
  --text-embeddings "${TEXT_EMBEDDINGS}" \
  --text-feature-key object \
  --embedding-key auto \
  --caption-key object \
  --model "${QWEN_MODEL}" \
  --model-type qwen2_5_vl \
  --local-files-only \
  --gradient-checkpointing \
  --device "${DEVICE}" \
  --dtype bf16 \
  --epochs 10 \
  --batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 1e-3 \
  --weight-decay 0.01 \
  --gradient-accumulation 1 \
  --max-length 64 \
  --prefix-tokens 8 \
  --projection-hidden 2048 \
  --split-level class \
  --images-per-class 10 \
  --val-ratio 0.1 \
  --seed 42 \
  --limit 0 \
  --max-val-samples 0 \
  --save-every 1 \
  --output-dir "${ADAPTER_OUTPUT_DIR}"
