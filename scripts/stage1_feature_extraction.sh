#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${EMDIT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"

export EMDIT_ROOT="${ROOT}"
export DATA_PATH="${DATA_PATH:-${ROOT}/dataset/Preprocessed_data_250Hz}"
export IMG_TRAIN="${IMG_TRAIN:-${ROOT}/dataset/images_set/training_images}"
export IMG_TEST="${IMG_TEST:-${ROOT}/dataset/images_set/test_images}"
export FEATURES_DIR="${FEATURES_DIR:-${ROOT}/dataset/emb/emb_image}"
export TEXT_PATH="${TEXT_PATH:-${ROOT}/captions/qwen/qwen_caption_text_features_object_train.pt}"
export ENCODER_ROOT="${ENCODER_ROOT:-${MODEL_SAVE_DIR:-${ROOT}/outputs/EMDiT/models}/encoder}"
export OUT_ROOT="${OUT_ROOT:-${ROOT}/dataset/emb/EMDiT}"
export DEVICE_NAME="${DEVICE_NAME:-${DEVICE:-cuda:0}}"

cd "${ROOT}/stage1_atm-s/Generation"

PYTHONPATH="${ROOT}/stage1_atm-s${PYTHONPATH:+:${PYTHONPATH}}" \
"${PYTHON_BIN}" - <<'PY'
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(os.environ["EMDIT_ROOT"])
PACKAGE_ROOT = ROOT / "stage1_atm-s"
sys.path.insert(0, str(PACKAGE_ROOT))

from eegdatasets import EEGDataset
from models.atms import ATMS, extract_id_from_string

DATA_PATH = Path(os.environ["DATA_PATH"])
IMG_TRAIN = Path(os.environ["IMG_TRAIN"])
IMG_TEST = Path(os.environ["IMG_TEST"])
FEATURES_DIR = Path(os.environ["FEATURES_DIR"])
TEXT_PATH = Path(os.environ["TEXT_PATH"])
ENCODER_ROOT = Path(os.environ["ENCODER_ROOT"])
OUT_ROOT = Path(os.environ["OUT_ROOT"])
OUT_ROOT.mkdir(parents=True, exist_ok=True)

SUBJECTS = [
    "sub-01", "sub-02", "sub-03", "sub-04", "sub-05",
    "sub-06", "sub-07", "sub-08", "sub-09", "sub-10",
]

REQUESTED_DEVICE = os.environ.get("DEVICE_NAME", "cuda:0")
DEVICE = torch.device(
    REQUESTED_DEVICE if torch.cuda.is_available() else "cpu"
)
BATCH_SIZE = 1024

def latest_best(subject):
    files = list((ENCODER_ROOT / subject).glob("*/best.pth"))
    if not files:
        raise FileNotFoundError(f"No best.pth for {subject}")
    return max(files, key=lambda p: p.stat().st_mtime)

@torch.no_grad()
def extract(subject, model, train):
    dataset = EEGDataset(
        str(DATA_PATH),
        img_dir_training=str(IMG_TRAIN),
        img_dir_test=str(IMG_TEST),
        features_dir=str(FEATURES_DIR),
        subjects=[subject],
        train=train,
        avg_trials=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    model.eval()
    subject_id = extract_id_from_string(subject)
    features, labels = [], []

    for batch in loader:
        eeg = batch[0].to(DEVICE).float()
        subject_ids = torch.full(
            (eeg.shape[0],),
            subject_id,
            dtype=torch.long,
            device=DEVICE,
        )
        features.append(model(eeg, subject_ids).float().cpu())
        labels.append(batch[1].cpu())

    return torch.cat(features), torch.cat(labels)

print(f"DATA_PATH={DATA_PATH}")
print(f"TEXT_PATH={TEXT_PATH}")
print(f"ENCODER_ROOT={ENCODER_ROOT}")
print(f"OUT_ROOT={OUT_ROOT}")

for subject in SUBJECTS:
    ckpt_path = latest_best(subject)
    print(f"\n[{subject}] encoder={ckpt_path}")

    model = ATMS(num_channels=63)
    model.load_state_dict(
        torch.load(ckpt_path, map_location="cpu", weights_only=True)
    )
    model.to(DEVICE)

    subject_dir = OUT_ROOT / subject
    subject_dir.mkdir(parents=True, exist_ok=True)

    for split, train in (("train", True), ("test", False)):
        features, labels = extract(subject, model, train)

        feature_path = subject_dir / f"eeg_features_{subject}_{split}.pt"
        meta_path = subject_dir / f"eeg_features_{subject}_{split}.meta.pt"

        torch.save(features, feature_path)
        torch.save(
            {
                "features": features,
                "labels": labels,
                "subject": subject,
                "subject_id": extract_id_from_string(subject),
                "split": split,
                "encoder_checkpoint": str(ckpt_path),
                "num_channels": 63,
                "avg_trials": True,
                "text_features_path": str(TEXT_PATH),
                "text_feature_key": "text_object",
                "projector_lr": 8e-4,
                "projector_steps": 1,
            },
            meta_path,
        )

        print(
            f"  {split}: {tuple(features.shape)} "
            f"labels={tuple(labels.shape)} -> {feature_path}"
        )

    del model
    torch.cuda.empty_cache()
PY
