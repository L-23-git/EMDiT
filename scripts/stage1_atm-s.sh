#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EMDIT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${ROOT}/stage1_atm-s/Generation"

DATA_PATH="${DATA_PATH:-${ROOT}/dataset/Preprocessed_data_250Hz}"
IMG_DIR_TRAINING="${IMG_DIR_TRAINING:-${ROOT}/dataset/images_set/training_images}"
FEATURES_DIR="${FEATURES_DIR:-${ROOT}/dataset/emb/emb_image}"
TEXT_FEATURES_PATH="${TEXT_FEATURES_PATH:-${ROOT}/captions/qwen/qwen_caption_text_features_object_train.pt}"
TEXT_FEATURE_KEY="${TEXT_FEATURE_KEY:-text_object}"
DEVICE="${DEVICE:-cuda:0}"

RUN_NAME="${RUN_NAME:-EMDiT}"
MODEL_SAVE_DIR="${MODEL_SAVE_DIR:-${ROOT}/outputs/${RUN_NAME}/models}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/${RUN_NAME}/outputs}"
LOG_DIR="${LOG_DIR:-${ROOT}/outputs/${RUN_NAME}/logs}"

mkdir -p "${MODEL_SAVE_DIR}" "${OUTPUT_DIR}" "${LOG_DIR}"

for SUBJECT in sub-01 sub-02 sub-03 sub-04 \
               sub-05 sub-06 sub-07 sub-08 \
               sub-09 sub-10
do
  echo "============================================================"
  echo "Training encoder: ${SUBJECT}"
  echo "Start: $(date '+%F %T')"
  echo "============================================================"

  "${PYTHON_BIN}" -u train.py \
    --data_path "${DATA_PATH}" \
    --img_dir_training "${IMG_DIR_TRAINING}" \
    --features_dir "${FEATURES_DIR}" \
    --text_features_path "${TEXT_FEATURES_PATH}" \
    --text_feature_key "${TEXT_FEATURE_KEY}" \
    --output_dir "${OUTPUT_DIR}" \
    --model_save_dir "${MODEL_SAVE_DIR}" \
    --subject "${SUBJECT}" \
    --total_epochs 100 \
    --batch_size 64 \
    --lr_encoder 3e-4 \
    --projector_lr 8e-4 \
    --projector_steps 1 \
    --projector_dropout 0.1 \
    --loss_alpha 0.90 \
    --gpu "${DEVICE}" \
    --seed 42 \
    --save_interval 10 \
    --val_ratio 0.1 \
    --patience 50 \
    --avg_trials \
    2>&1 | tee "${LOG_DIR}/${SUBJECT}.log"

  echo "Finished: ${SUBJECT} | $(date '+%F %T')"
done

echo "All subjects completed."
