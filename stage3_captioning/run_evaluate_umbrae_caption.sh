#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PREDICTIONS="${PREDICTIONS:?Set PREDICTIONS to predictions.jsonl}"
CAPTIONS="${CAPTIONS:?Set CAPTIONS to the reference caption JSONL}"
CAPTION_KEY="${CAPTION_KEY:-object}"
REFERENCE_KEYS="${REFERENCE_KEYS:-}"

SPLIT_LEVEL="${SPLIT_LEVEL:-test}"
IMAGES_PER_CLASS="${IMAGES_PER_CLASS:-10}"
VAL_RATIO="${VAL_RATIO:-0.1}"
SEED="${SEED:-42}"
IMAGE_ROOT="${IMAGE_ROOT:-${DATA_ROOT}/dataset/images_set/test_images}"
CLIP_DEVICE="${CLIP_DEVICE:-cuda:0}"
CLIP_BATCH_SIZE="${CLIP_BATCH_SIZE:-32}"
OUTPUT="${OUTPUT:-$(dirname "${PREDICTIONS}")/caption_metrics_umbrae10.json}"

extra_args=()
if [[ "${SKIP_CLIP:-0}" == "1" ]]; then
  extra_args+=(--skip-clip)
fi
if [[ "${SKIP_METEOR:-0}" == "1" ]]; then
  extra_args+=(--skip-meteor)
fi
if [[ "${SKIP_SPICE:-0}" == "1" ]]; then
  extra_args+=(--skip-spice)
fi
if [[ -n "${REFERENCE_KEYS}" ]]; then
  read -r -a reference_keys <<< "${REFERENCE_KEYS}"
  extra_args+=(--reference-keys "${reference_keys[@]}")
fi

if [[ "${SKIP_METEOR:-0}" != "1" || "${SKIP_SPICE:-0}" != "1" ]]; then
  if ! command -v java >/dev/null 2>&1; then
    echo "Java is required for METEOR and SPICE." >&2
    exit 2
  fi
fi

mkdir -p "$(dirname "${OUTPUT}")"

"${PYTHON_BIN}" -u "${SCRIPT_DIR}/evaluate_umbrae_caption.py" \
  --predictions "${PREDICTIONS}" \
  --captions "${CAPTIONS}" \
  --caption-key "${CAPTION_KEY}" \
  --split-level "${SPLIT_LEVEL}" \
  --images-per-class "${IMAGES_PER_CLASS}" \
  --val-ratio "${VAL_RATIO}" \
  --seed "${SEED}" \
  --image-root "${IMAGE_ROOT}" \
  --clip-device "${CLIP_DEVICE}" \
  --clip-batch-size "${CLIP_BATCH_SIZE}" \
  "${extra_args[@]}" \
  --output "${OUTPUT}"

echo "UMBRAE caption metrics: ${OUTPUT}"
