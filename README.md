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

[Overview](#overview) · [Method](#method) · [Main Results](#main-results) · [Qualitative Results](#appendix-qualitative-results) · [Installation](#installation) · [Step-by-step Commands](#step-by-step-reproduction-commands) · [Citation](#citation)

</div>

---

## Overview

EMDiT is a unified conditional-generation framework for **EEG image reconstruction** and **EEG captioning**. It learns an image-text-aligned EEG representation and then models the aligned EEG, image, and text features as separate token streams in a multi-stream multimodal diffusion transformer (MM-DiT). Cross-modal attention and mask-conditioned diffusion enable one backbone to support both decoding tasks as well as bidirectional feature-level mappings.

**Core properties**

- **Joint image-text alignment:** a learnable image-side projection and subject-specific ATM EEG encoders map visual, textual, and neural signals into a shared representation space.
- **Unified mask-conditioned generation:** EEG, image, and text form modality-specific token streams coupled by cross-modal attention.
- **Complementary supervision:** text supervision improves high-level reconstruction, while visual features enrich EEG captions with fine-grained grounding.
- **Complete pipeline:** three training stages, multimodal output decoders, image reconstruction evaluation, and EEG captioning evaluation are included in this repository.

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

### Image Reconstruction and MEG Generalization

<p align="center">
  <a href="assets/table_reconstruction.png">
    <img src="assets/table_reconstruction.png" alt="EEG image reconstruction and MEG generalization results" width="98%">
  </a>
</p>

<p align="center"><b>EEG image reconstruction and MEG generalization results.</b> Image reconstruction on THINGS-EEG (subject <code>sub-08</code>) and THINGS-MEG (four-subject average). Bold marks the best result and underlined values mark the second-best result.</p>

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

## Appendix Qualitative Results

### Sub-08 Image Reconstruction

<p align="center">
  <img src="assets/supp_recon_sub-08.jpg" alt="Additional qualitative reconstruction results for sub-08" width="94%">
</p>

<p align="center"><b>Additional image reconstruction cases for sub-08.</b> Best, median, and worst EEG image reconstruction results.</p>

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

## Step-by-step Reproduction Commands

Every command below is intended to be run from the repository root. Paths can be overridden with the corresponding environment variables.

### Step 1 · Train Stage I ATM-S encoders

```bash
conda activate mm_dit
export EMDIT_ROOT="$(pwd)"
export PYTHON_BIN="$(which python)"
export CUDA_VISIBLE_DEVICES=0

bash scripts/stage1_atm-s.sh
```

Outputs are saved under `outputs/EMDiT/models/encoder/sub-XX/`.

### Step 2 · Extract Stage I EEG features

```bash
bash scripts/stage1_feature_extraction.sh
```

Outputs are saved under `dataset/emb/EMDiT/sub-XX/` as `eeg_features_sub-XX_train.pt` and `eeg_features_sub-XX_test.pt`.

### Step 3 · Train the Stage II multi-stream MM-DiT

```bash
bash scripts/stage2_mm_dit_training.sh
```

The best checkpoint is saved to `outputs/13_32/best.pt`.

### Step 4 · Generate Stage II image and text embeddings

```bash
bash scripts/stage2_reference.sh
```

By default, this runs both `eeg_to_image` and `eeg_to_text` for `sub-08` and writes:

```text
outputs/13_32/embedding_200/eeg_to_image_image.pt
outputs/13_32/embedding_200/eeg_to_text_text.pt
```

For another subject:

```bash
SUBJECT_ID=0 SUBJECT_TAG=sub-01 bash scripts/stage2_reference.sh
```

### Step 5 · Train the initial-latent predictor

```bash
bash scripts/stage3_initial_latent_training.sh
```

The Ridge model and EEG normalization statistics are saved under:

```text
stage3_reconstruction/initial_latent_prediction/runs/sdxl_turbo_sub-08/model/
```

### Step 6 · Predict initial latents

```bash
bash scripts/stage3_initial_latent_reference.sh
```

The predicted latent file is saved to:

```text
stage3_reconstruction/initial_latent_prediction/runs/sdxl_turbo_sub-08/predictions_test/predicted_sdxl_turbo_latents.npy
```

### Step 7 · Generate and evaluate reconstructed images

```bash
bash scripts/stage3_reconstruction.sh
```

This uses the latent predictor, SDXL-Turbo, and IP-Adapter, then evaluates PixCorr, SSIM, AlexNet(2), AlexNet(5), Inception, CLIP, EfficientNet-B, and SwAV.

To run without the predicted initial latent:

```bash
RECONSTRUCTION_MODE=ip_adapter bash scripts/stage3_reconstruction.sh
```

### Step 8 · Train the captioning soft-prefix adapter

```bash
conda activate mm_dit_textdecoder
export EMDIT_ROOT="$(pwd)"
export PYTHON_BIN="$(which python)"
export CUDA_VISIBLE_DEVICES=0

bash scripts/stage3_adapter_training.sh
```

The best adapter checkpoint is saved to `outputs/text_decoder/best.pt`.

### Step 9 · Decode and evaluate EEG captions

```bash
bash scripts/stage3_captioning.sh
```

Predictions are written to `outputs/captioning/predictions.jsonl`, and the ten captioning metrics are written to `outputs/captioning/caption_metrics_umbrae10.json`. METEOR and SPICE require a Java runtime.

### Step 10 · Run the unit tests

```bash
python -m unittest discover -s stage3_captioning/tests -v
```

## Output Format

- Stage I checkpoints: `best.pth` and `image_projector.pth` inside each subject directory.
- Stage II checkpoints: `best.pt` and `last.pt`, using the `mm_dit_prior_multisubject_v1` format.
- Stage II embeddings: PyTorch tensors with shape `[N, 1024]`.
- Reconstruction outputs: generated images organized by class index, plus CSV/JSON metric files and round summaries.
- Captioning outputs: JSONL prediction records and a JSON file containing BLEU-1–4, METEOR, ROUGE, CIDEr, SPICE, CLIP-S, and RefCLIP-S.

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

We thank the authors and maintainers of the public datasets, pretrained models, and open-source projects that made this work possible. In particular, we acknowledge the THINGS-EEG and THINGS-MEG teams for releasing their datasets and experimental resources, and the authors of ATM for providing the EEG encoder foundation on which Stage I is built. We also acknowledge the developers of [CLIP](https://github.com/openai/CLIP) / [OpenCLIP](https://github.com/mlfoundations/open_clip), [DiT](https://github.com/facebookresearch/DiT), [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo), [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter), and [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), as well as the authors of UMBRAE for the caption evaluation protocol used in our experiments.

This repository is an independent research implementation prepared by the EMDiT authors. Any errors or omissions are our own.
