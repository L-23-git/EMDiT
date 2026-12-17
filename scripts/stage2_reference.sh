#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EMDIT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${ROOT}"

RUN_NAME="${RUN_NAME:-13_32}"
SUBJECT_ID="${SUBJECT_ID:-7}"
SUBJECT_TAG="${SUBJECT_TAG:-sub-08}"
DEVICE="${DEVICE:-cuda:0}"
TASKS="${TASKS:-eeg_to_image eeg_to_text}"

PRIOR="${PRIOR:-${OUTPUT:-${ROOT}/outputs/${RUN_NAME}/best.pt}}"
TEST_EEG="${TEST_EEG:-${ROOT}/dataset/emb/EMDiT/${SUBJECT_TAG}/eeg_features_${SUBJECT_TAG}_test.pt}"
CLIP_EMB="${CLIP_EMB:-${ROOT}/dataset/emb/emb_image/ViT-H-14_features_test.pt}"
TEXT_EMB="${TEXT_EMB:-${ROOT}/captions/qwen/qwen_caption_text_features_object_test.pt}"
EVAL_ROOT="${EVAL_ROOT:-${ROOT}/outputs/${RUN_NAME}}"
EMBED_DIR="${EMBED_DIR:-${EVAL_ROOT}/embedding_200}"

mkdir -p "${EMBED_DIR}"

read -r -a TASK_NAMES <<< "${TASKS}"

PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
"${PYTHON_BIN}" -u -m stage2_mm_dit.evaluate_multisubject \
  --prior "$PRIOR" \
  --eeg-embeddings "$TEST_EEG" \
  --clip-embeddings "$CLIP_EMB" \
  --text-embeddings "$TEXT_EMB" \
  --text-feature-key object \
  --subject-id "$SUBJECT_ID" \
  --tasks "${TASK_NAMES[@]}" \
  --guidance-scale 2 \
  --inference-steps 50 \
  --scheduler diffusers \
  --seed 42 \
  --device "$DEVICE" \
  --output-dir "$EMBED_DIR"
