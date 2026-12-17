#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EMDIT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
PREDICTION_DIR="${PREDICTION_DIR:-${ROOT}/outputs/captioning}"
CHECKPOINT="${CHECKPOINT:-${ADAPTER_OUTPUT_DIR:-${ROOT}/outputs/text_decoder}/best.pt}"
GENERATED_EMBEDDINGS="${GENERATED_EMBEDDINGS:-${EMBED_DIR:-${ROOT}/outputs/13_32/embedding_200}/eeg_to_text_text.pt}"
CAPTIONS="${CAPTIONS:-${ROOT}/captions/qwen/test_images_qwen_object_captions.jsonl}"
IMAGE_ROOT="${IMAGE_ROOT:-${ROOT}/dataset/images_set/test_images}"
QWEN_MODEL="${QWEN_MODEL:-${ROOT}/model/Qwen2.5-VL-7B-Instruct}"
PREDICTIONS="${PREDICTIONS:-${PREDICTION_DIR}/predictions.jsonl}"
METRICS_OUTPUT="${METRICS_OUTPUT:-${PREDICTION_DIR}/caption_metrics_umbrae10.json}"

mkdir -p "${PREDICTION_DIR}"
cd "${ROOT}/stage3_captioning"

"${PYTHON_BIN}" -u decode_text_embeddings.py \
  --checkpoint "${CHECKPOINT}" \
  --generated-embeddings "${GENERATED_EMBEDDINGS}" \
  --captions "${CAPTIONS}" \
  --caption-key object \
  --text-feature-key object \
  --embedding-key auto \
  --split-level test \
  --trials-per-image 1 \
  --trial-aggregate mean \
  --model "${QWEN_MODEL}" \
  --model-type qwen2_5_vl \
  --local-files-only \
  --device "${DEVICE}" \
  --dtype bf16 \
  --batch-size 8 \
  --max-new-tokens 64 \
  --output "${PREDICTIONS}"

"${PYTHON_BIN}" -u evaluate_umbrae_caption.py \
  --predictions "${PREDICTIONS}" \
  --captions "${CAPTIONS}" \
  --caption-key object \
  --split-level test \
  --image-root "${IMAGE_ROOT}" \
  --clip-device "${DEVICE}" \
  --clip-batch-size 32 \
  --output "${METRICS_OUTPUT}"
