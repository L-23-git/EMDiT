#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EMDIT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${ROOT}"

DATA_ROOT="${DATA_ROOT:-${ROOT}}"
EEG_ROOT="${EEG_ROOT:-${ROOT}/dataset/emb/EMDiT}"
CLIP_EMBEDDINGS="${CLIP_EMBEDDINGS:-${ROOT}/dataset/emb/emb_image/ViT-H-14_features_train.pt}"
TEXT_EMBEDDINGS="${TEXT_EMBEDDINGS:-${ROOT}/captions/qwen/qwen_caption_text_features_object_train.pt}"
TEXT_FEATURE_KEY="${TEXT_FEATURE_KEY:-object}"
DEVICE="${DEVICE:-cuda:0}"

RUN_NAME="${RUN_NAME:-13_32}"
OUTPUT="${OUTPUT:-${DATA_ROOT}/outputs/${RUN_NAME}/best.pt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$(dirname "${OUTPUT}")}"

mkdir -p "${OUTPUT_ROOT}" "$(dirname "${OUTPUT}")"

PYTHONUNBUFFERED=1 \
PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
"${PYTHON_BIN}" -u -m stage2_mm_dit.train \
--eeg-embeddings \
    "$EEG_ROOT/sub-01/eeg_features_sub-01_train.pt" \
    "$EEG_ROOT/sub-02/eeg_features_sub-02_train.pt" \
    "$EEG_ROOT/sub-03/eeg_features_sub-03_train.pt" \
    "$EEG_ROOT/sub-04/eeg_features_sub-04_train.pt" \
    "$EEG_ROOT/sub-05/eeg_features_sub-05_train.pt" \
    "$EEG_ROOT/sub-06/eeg_features_sub-06_train.pt" \
    "$EEG_ROOT/sub-07/eeg_features_sub-07_train.pt" \
    "$EEG_ROOT/sub-08/eeg_features_sub-08_train.pt" \
    "$EEG_ROOT/sub-09/eeg_features_sub-09_train.pt" \
    "$EEG_ROOT/sub-10/eeg_features_sub-10_train.pt" \
--subject-ids 0 1 2 3 4 5 6 7 8 9 \
--validation-subject-index 7 \
--clip-embeddings "$CLIP_EMBEDDINGS" \
--text-embeddings "$TEXT_EMBEDDINGS" \
--text-feature-key "$TEXT_FEATURE_KEY" \
--tasks \
    eeg_to_image \
    image_to_eeg \
    eeg_to_text \
    text_to_eeg \
    image_to_text \
    text_to_image \
--task-weight-eeg-image 0.1666667 \
--task-weight-image-eeg 0.1666667 \
--task-weight-eeg-text 0.1666667 \
--task-weight-text-eeg 0.1666667 \
--task-weight-image-text 0.1666667 \
--task-weight-text-image 0.1666667 \
--clip-repeat 1 \
--split-level class \
--images-per-class 10 \
--val-ratio 0.1 \
--condition-dropout 0.1 \
--normalize-noise-loss \
--semantic-loss-weight 0.5 \
--infonce-relative-weight 0.2 \
--infonce-temperature 0.07 \
--semantic-min-alpha 0.1 \
--eeg-tokens 16 \
--image-tokens 8 \
--text-tokens 16 \
--token-dim 256 \
--depth 16 \
--heads 8 \
--time-embed-dim 256 \
--mlp-ratio 4.0 \
--dropout 0.1 \
--device "$DEVICE" \
--output "$OUTPUT" \
--checkpoint-every 5 \
--no-early-stopping \
--epochs 60 \
--batch-size 512 \
--learning-rate 1e-4 \
--weight-decay 0.01 \
--warmup-steps 1000 \
--ema-decay 0.9995
