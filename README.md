<div align="center">

# EMDiT: A Multimodal Diffusion Transformer for Unified EEG Decoding

**Weihao Li**<sup>1,\*</sup> &nbsp;&nbsp;
**Jiaxin Qi**<sup>2,\*</sup> &nbsp;&nbsp;
**Shaofeng Zhang**<sup>1</sup> &nbsp;&nbsp;
**Xinting Hu**<sup>1</sup>

<sup>1</sup>University of Science and Technology of China<br>
<sup>2</sup>Computer Network Information Center (CNIC) of the Chinese Academy of Sciences (CAS)

<sub><sup>*</sup>Equal contribution.</sub>

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](#installation)
[![Tasks](https://img.shields.io/badge/Tasks-EEG%20Reconstruction%20%7C%20EEG%20Captioning-0F766E)](#overview)
[![Code](https://img.shields.io/badge/Official-Implementation-17263A)](https://github.com/L-23-git/EMDiT)

[Overview](#overview) · [Method](#method) · [Main Results](#main-results) · [More Qualitative Results](#more-qualitative-results) · [Installation](#installation) · [Reproduction Steps](#reproduction-steps) · [Citation](#citation)

</div>

---

## Overview

EMDiT is a unified conditional-generation framework for **EEG image reconstruction** and **EEG captioning**. It learns an image-text-aligned EEG representation and then models the aligned EEG, image, and text features as separate token streams in a multi-stream multimodal diffusion transformer (MM-DiT). Cross-modal attention and mask-conditioned diffusion enable one backbone to support both decoding tasks as well as bidirectional feature-level mappings.

**Contributions**

- **Joint image-text space in MM-DiT:** we construct a joint image-text space within a multi-stream MM-DiT, where EEG, image, and text streams interact through modality-specific tokens and cross-modal attention.
- **Unified mask-conditioned generation:** a single backbone supports both EEG image reconstruction and EEG captioning, as well as bidirectional EEG-image, EEG-text, and image-text mappings, without task-specific branches.
- **Empirical insight:** controlled ablations show that MM-DiT's joint image-text space improves high-level reconstruction and captioning relative to image-only and text-only variants, respectively.

## Method

<p align="center">
  <img src="assets/figure2.png" alt="Overview of EMDiT" width="96%">
</p>

<p align="center"><b>EMDiT framework overview.</b> Stage I learns an image-text-aligned EEG representation; Stage II models EEG, image, and text streams with a multi-stream MM-DiT; Stage III decodes generated features into images and captions.</p>

EMDiT consists of three stages:

1. **Image-text-aligned EEG encoder.** A residual image-side projection is trained with symmetric contrastive learning against Qwen-generated caption features. Subject-specific ATM EEG encoders are then trained to predict the aligned image-text features from EEG.
2. **Multi-stream MM-DiT.** The aligned EEG feature, image feature, and text feature are projected into modality-specific token streams. The default model uses `16 / 8 / 16` tokens for EEG / image / text, token width `256`, `16` blocks, and `8` attention heads. Visibility and target masks define the condition and target modalities, while condition dropout enables classifier-free guidance.
3. **Multimodal output decoding.** Image features are decoded by SDXL-Turbo with IP-Adapter, optionally initialized from a subject-specific latent predicted by Ridge regression. Text features are mapped to soft-prefix tokens for a frozen Qwen2.5-VL-7B-Instruct model.

## Main Results

### EEG Image Reconstruction

<p align="center">
  <a href="assets/table_reconstruction.png">
    <img src="assets/table_reconstruction.png" alt="EEG image reconstruction results on Things-EEG and Things-MEG" width="98%">
  </a>
</p>

<p align="center"><b>EEG Image Reconstruction on Things-EEG and Things-MEG.</b> Results on Things-EEG (subject <code>sub-08</code>) and Things-MEG (four-subject average). Bold marks the best result and underlined values mark the second-best result.</p>

EMDiT jointly modeling EEG, image, and text (`B,I,T`) improves high-level reconstruction over the image-only control (`B,I`) on both datasets. On THINGS-EEG, it obtains the strongest overall performance on Inception, CLIP, EffNet-B, and SwAV while remaining competitive on pixel-level metrics.

<p align="center">
  <img src="assets/figure3.jpg" alt="Qualitative EEG image reconstruction comparison" width="96%">
</p>

<p align="center"><b>Qualitative EEG image reconstruction comparison.</b> Representative results on THINGS-EEG (subject <code>sub-08</code>).</p>

### EEG Captioning on THINGS-EEG

<p align="center">
  <a href="assets/table_captioning.png">
    <img src="assets/table_captioning.png" alt="EEG captioning results on THINGS-EEG" width="98%">
  </a>
</p>

<p align="center"><b>EEG captioning results on THINGS-EEG.</b> Results on subject <code>sub-08</code>. Non-EEG references are shown for context and are not included in the best/second-best marking.</p>

The joint model (`B,I,T`) improves semantic captioning metrics over the text-only control (`B,T`), including BLEU-3, BLEU-4, METEOR, ROUGE, CIDEr, SPICE, CLIP-S, and RefCLIP-S. The image stream provides additional visual grounding for EEG-generated descriptions.

## More Qualitative Results

### Sub-08 EEG Image Reconstruction

<p align="center">
  <img src="assets/supp_recon_sub-08.jpg" alt="Additional qualitative reconstruction results for sub-08" width="94%">
</p>

<p align="center"><b>Additional EEG image reconstruction cases for sub-08.</b> Best, median, and worst EEG image reconstruction results.</p>

### Sub-08 EEG Captioning

<p align="center">
  <img src="assets/supp_caption_sub-08.png" alt="Additional qualitative captioning results for sub-08" width="96%">
</p>

<p align="center"><b>Additional EEG captioning cases for sub-08.</b> Best, median, and worst EEG captioning results.</p>

## Repository Structure

```text
EMDiT/
├── assets/                         # Paper figures and rendered result tables used in this README
├── scripts/                        # End-to-end launch scripts for all three stages
├── stage1_atm-s/                   # Stage I: alignment space and subject-specific ATM EEG encoders
├── stage2_mm_dit/                  # Stage II: multi-stream mask-conditioned MM-DiT
├── stage3_captioning/              # Stage III: Qwen soft-prefix adapter, decoding, and metrics
├── stage3_reconstruction/          # Stage III: latent predictor, SDXL-Turbo/IP-Adapter, metrics
└── environment.yml                 # Main reference environment
```

## Installation

Two Conda environments are provided because SDXL-Turbo and Qwen2.5-VL use different dependency sets.

```bash
git clone https://github.com/L-23-git/EMDiT.git
cd EMDiT

conda env create -f environment.yml
conda activate mm_dit

conda env create -f stage3_captioning/captioning.yml
conda activate mm_dit_textdecoder
```

The YAML files are reference environments exported from Linux/CUDA machines. On another platform or CUDA version, install compatible PyTorch and CUDA builds and keep the remaining package versions close to the YAML files.

Before running the pipeline, set the repository root and Python executable:

```bash
export EMDIT_ROOT="$(pwd)"
export PYTHON_BIN="$(which python)"
export CUDA_VISIBLE_DEVICES=0
```

## Data and Checkpoints

The repository contains code and paper figures only. EEG data, images, precomputed features, captions, model weights, and EMDiT checkpoints are not redistributed. The scripts expect the following layout:

```text
EMDiT/
├── dataset/
│   ├── Preprocessed_data_250Hz/
│   │   └── sub-01 ... sub-10/
│   │       ├── preprocessed_eeg_training.npy
│   │       └── preprocessed_eeg_test.npy
│   ├── images_set/
│   │   ├── training_images/
│   │   └── test_images/
│   └── emb/
│       ├── emb_image/
│       │   ├── ViT-H-14_features_train.pt
│       │   └── ViT-H-14_features_test.pt
│       └── EMDiT/                  # Created by stage1_feature_extraction.sh
├── captions/
│   └── qwen/
│       ├── training_images_qwen_object_captions.jsonl
│       ├── test_images_qwen_object_captions.jsonl
│       ├── qwen_caption_text_features_object_train.pt
│       └── qwen_caption_text_features_object_test.pt
├── model/
│   ├── sdxl-turbo-diffusers/
│   ├── ip-adapter/
│   │   └── sdxl_models/ip-adapter_sdxl_vit-h.safetensors
│   └── Qwen2.5-VL-7B-Instruct/
├── outputs/
└── stage3_reconstruction/initial_latent_prediction/data/
    ├── sub-08/
    │   ├── preprocessed_eeg_training.npy
    │   └── preprocessed_eeg_test.npy
    └── thingseeg2_metadata/train_images.npy
```

### Data conventions

- **THINGS-EEG2:** download the dataset from the official [OSF release](https://osf.io/3jk45/). Preprocessing in the paper uses 0.1–100 Hz band-pass filtering, 0–1,000 ms trials, 200 ms pre-stimulus baseline correction, and 250 Hz downsampling.
- **CLIP features:** each `.pt` file should be a dictionary containing `img_features` and `text_features`. Stage I replaces the per-image text targets with Qwen feature vectors while retaining the cached CLIP image features.
- **Qwen text features:** each feature `.pt` file should contain a `text_object` tensor and an `image` field aligned with the image order. Caption JSONL records should contain `image`, `class`, `captions.object`, and `references`.
- **Pretrained models:** download [CLIP ViT-H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K), [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo), [IP-Adapter](https://huggingface.co/h94/IP-Adapter), and [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), then place them under `model/`.
- **Initial-latent predictor:** `train_images.npy` is a numeric array with shape `(N, H, W, 3)` aligned with the training EEG conditions. The predictor is fitted only on training data.

## Reproduction Steps

Run the commands from the repository root. Input and output locations are controlled by environment variables; replace the `<...>` placeholders with your own paths.

```bash
export EMDIT_ROOT="$(pwd)"
export CUDA_VISIBLE_DEVICES=0
```

### Stage I · Image-Text-Aligned EEG Representations

```bash
conda activate mm_dit
export PYTHON_BIN="$(which python)"

export MODEL_SAVE_DIR="<stage1_model_dir>"
export OUTPUT_DIR="<stage1_result_dir>"
export LOG_DIR="<stage1_log_dir>"
export OUT_ROOT="<stage1_feature_dir>"

bash scripts/stage1_atm-s.sh
bash scripts/stage1_feature_extraction.sh
```

- Encoder checkpoints and image-side projection: `$MODEL_SAVE_DIR/encoder/<subject>/<run>/`
- Training logs and results: `$LOG_DIR/` and `$OUTPUT_DIR/`
- Extracted EEG features: `$OUT_ROOT/<subject>/eeg_features_<subject>_{train,test}.pt`

### Stage II · Mask-Conditioned Multimodal Diffusion

```bash
conda activate mm_dit
export PYTHON_BIN="$(which python)"

export EEG_ROOT="<stage1_feature_dir>"
export OUTPUT="<stage2_checkpoint_path>"
export EMBED_DIR="<stage2_embedding_dir>"

bash scripts/stage2_mm_dit_training.sh
bash scripts/stage2_reference.sh
```

- Trained MM-DiT checkpoint: `$OUTPUT`
- Generated embeddings: `$EMBED_DIR/eeg_to_image_image.pt` and `$EMBED_DIR/eeg_to_text_text.pt`

For another subject, override the subject identifiers:

```bash
SUBJECT_ID=<subject_index> SUBJECT_TAG=<subject_name> bash scripts/stage2_reference.sh
```

### Stage III · Multimodal Output Decoding

#### EEG Image Reconstruction

```bash
conda activate mm_dit
export PYTHON_BIN="$(which python)"

export EMBED_DIR="<stage2_embedding_dir>"
export PREDICTED_EMBEDDING="$EMBED_DIR/eeg_to_image_image.pt"
export RUN_DIR="<latent_run_dir>"
export LATENT_OUTPUT_DIR="<latent_prediction_dir>"
export OUTPUT_DIR="<reconstruction_image_dir>"
export METRIC_DIR="<reconstruction_metric_dir>"

bash scripts/stage3_initial_latent_training.sh
bash scripts/stage3_initial_latent_reference.sh
bash scripts/stage3_reconstruction.sh
```

- Initial-latent model and normalization statistics: `$RUN_DIR/model/`
- Predicted latents: `$LATENT_OUTPUT_DIR/predicted_sdxl_turbo_latents.npy`
- Generated images: `$OUTPUT_DIR/`
- Reconstruction metrics: `$METRIC_DIR/`

To run without the predicted initial latent:

```bash
RECONSTRUCTION_MODE=ip_adapter bash scripts/stage3_reconstruction.sh
```

#### EEG Captioning

```bash
conda activate mm_dit_textdecoder
export PYTHON_BIN="$(which python)"

export CAPTIONS="<training_caption_jsonl>"
export TEXT_EMBEDDINGS="<training_text_feature_file>"
export QWEN_MODEL="<qwen_model_dir>"
export ADAPTER_OUTPUT_DIR="<adapter_checkpoint_dir>"

bash scripts/stage3_adapter_training.sh

export EMBED_DIR="<stage2_embedding_dir>"
export GENERATED_EMBEDDINGS="$EMBED_DIR/eeg_to_text_text.pt"
export CAPTIONS="<test_caption_jsonl>"
export IMAGE_ROOT="<test_image_dir>"
export PREDICTION_DIR="<captioning_output_dir>"
export PREDICTIONS="$PREDICTION_DIR/predictions.jsonl"
export METRICS_OUTPUT="$PREDICTION_DIR/caption_metrics_umbrae10.json"

bash scripts/stage3_captioning.sh
```

- Soft-prefix adapter checkpoint: `$ADAPTER_OUTPUT_DIR/best.pt`
- Predicted captions: `$PREDICTIONS`
- Captioning metrics: `$METRICS_OUTPUT`
- METEOR and SPICE require a Java runtime

To verify the captioning utilities:

```bash
python -m unittest discover -s stage3_captioning/tests -v
```

## Citation

```bibtex
@misc{li2026emdit,
  title  = {EMDiT: A Multimodal Diffusion Transformer for Unified EEG Decoding},
  author = {Li, Weihao and Qi, Jiaxin and Zhang, Shaofeng and Hu, Xinting},
  year   = {2026},
  url    = {https://github.com/L-23-git/EMDiT}
}
```

## Acknowledgements

We thank the THINGS-EEG and THINGS-MEG teams for releasing their datasets and experimental resources, and all authors and maintainers of the open-source models and tools used in this work.

This repository is an independent research implementation prepared by the EMDiT authors. Any errors or omissions are our own.
