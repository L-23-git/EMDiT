#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PREDICTIONS_ROOT="${PREDICTIONS_ROOT:-${DATA_ROOT}/outputs/cvpr}"
CAPTIONS="${CAPTIONS:-${DATA_ROOT}/captions/qwen/test_images_qwen_object_captions.jsonl}"
IMAGE_ROOT="${IMAGE_ROOT:-${DATA_ROOT}/dataset/images_set/test_images}"
CLIP_DEVICE="${CLIP_DEVICE:-cuda:0}"
CLIP_BATCH_SIZE="${CLIP_BATCH_SIZE:-32}"
SUBJECTS="${SUBJECTS:-sub-01 sub-02 sub-03 sub-04 sub-05 sub-06 sub-07 sub-09 sub-10}"

cd "${SCRIPT_DIR}"

for SUBJECT in ${SUBJECTS}; do
  OUTPUT_DIR="${PREDICTIONS_ROOT}/${SUBJECT}/embedding_200"
  "${PYTHON_BIN}" -u evaluate_umbrae_caption.py \
    --predictions "${OUTPUT_DIR}/predictions.jsonl" \
    --captions "${CAPTIONS}" \
    --caption-key object \
    --split-level test \
    --image-root "${IMAGE_ROOT}" \
    --clip-device "${CLIP_DEVICE}" \
    --clip-batch-size "${CLIP_BATCH_SIZE}" \
    --output "${OUTPUT_DIR}/caption_metrics_umbrae10.json"
done
