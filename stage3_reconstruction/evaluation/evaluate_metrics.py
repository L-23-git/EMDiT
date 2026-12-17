#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy as sp
import torch
from PIL import Image
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity as ssim
from torchvision import transforms
from torchvision.models.feature_extraction import create_feature_extractor
from tqdm import tqdm

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-images",
        default="/EMDiT/test_images",
        help="Directory containing one ground-truth image per class",
    )
    parser.add_argument(
        "--generated",
        default="/EMDiT/outputs/sub-08",
        help="Directory containing generated images",
    )
    parser.add_argument(
        "--output-dir",
        default="/EMDiT/outputs/sub-08/metrics",
        help="Directory for the CSV and JSON results",
    )
    parser.add_argument("--generated-index", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-swav", action="store_true")
    return parser.parse_args()

def image_files(directory):
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )

def collect_images(root, generated_index=0):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    subdirs = sorted(path for path in root.iterdir() if path.is_dir())
    if subdirs:
        result = {}
        for directory in subdirs:
            files = image_files(directory)
            if files:
                result[directory.name] = files[min(generated_index, len(files) - 1)]
        return result

    files = image_files(root)
    if generated_index >= len(files):
        return {}
    if generated_index > 0:
        files = files[generated_index::generated_index + 1]
    return {path.stem: path for path in files}

def load_image(path, image_size):
    with Image.open(path) as source:
        image = source.convert("RGB")
        transform = transforms.Compose(
            [
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
            ]
        )
        return transform(image)

def load_pairs(test_images, generated, image_size, generated_index):
    originals = collect_images(test_images)
    reconstructions = collect_images(generated, generated_index=generated_index)

    keys = sorted(originals)
    missing = [key for key in keys if key not in reconstructions]
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(
            f"Missing generated images for {len(missing)} classes, including: {preview}"
        )
    if len(keys) != 200:
        print(f"Warning: expected 200 paired classes, found {len(keys)}")

    gt_images = torch.stack(
        [load_image(originals[key], image_size) for key in tqdm(keys, desc="Loading GT")]
    )
    rec_images = torch.stack(
        [
            load_image(reconstructions[key], image_size)
            for key in tqdm(keys, desc="Loading reconstructions")
        ]
    )
    return keys, gt_images, rec_images

def pixel_correlation(gt_images, rec_images):
    resize = transforms.Resize(
        425,
        interpolation=transforms.InterpolationMode.BILINEAR,
    )
    gt = resize(gt_images).reshape(len(gt_images), -1).numpy()
    rec = resize(rec_images).reshape(len(rec_images), -1).numpy()
    scores = [
        np.corrcoef(gt[index], rec[index])[0, 1]
        for index in tqdm(range(len(gt)), desc="PixCorr")
    ]
    return float(np.mean(scores)), scores

def ssim_score(gt_images, rec_images):
    resize = transforms.Resize(
        425,
        interpolation=transforms.InterpolationMode.BILINEAR,
    )
    gt_gray = rgb2gray(resize(gt_images).permute(0, 2, 3, 1).numpy())
    rec_gray = rgb2gray(resize(rec_images).permute(0, 2, 3, 1).numpy())
    scores = [
        ssim(
            rec,
            gt,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
            data_range=1.0,
        )
        for gt, rec in tqdm(zip(gt_gray, rec_gray), total=len(gt_gray), desc="SSIM")
    ]
    return float(np.mean(scores)), scores

def extract_feature_extractor(model, images, preprocess, node, device, batch_size):
    features = []
    model.eval().requires_grad_(False)
    with torch.no_grad():
        for batch in images.split(batch_size):
            output = model(preprocess(batch).to(device))
            value = output if node is None else output[node]
            features.append(value.float().flatten(1).cpu())
    return torch.cat(features)

def extract_clip(clip_model, images, preprocess, device, batch_size):
    features = []
    clip_model = clip_model.float().eval()
    with torch.no_grad():
        for batch in images.split(batch_size):
            inputs = preprocess(batch).to(device=device, dtype=torch.float32)
            value = clip_model.encode_image(inputs)
            features.append(value.float().flatten(1).cpu())
    return torch.cat(features)

def two_way_identification(gt_features, rec_features):
    gt = gt_features.numpy()
    rec = rec_features.numpy()
    n = len(gt)
    correlation = np.corrcoef(gt, rec)
    correlation = correlation[:n, n:]
    congruents = np.diag(correlation)
    success = correlation < congruents
    return float(np.mean(np.sum(success, 0)) / (n - 1))

def feature_correlation_distance(gt_features, rec_features):
    gt = gt_features.numpy()
    rec = rec_features.numpy()
    distances = [
        sp.spatial.distance.correlation(gt[index], rec[index])
        for index in range(len(gt))
    ]
    return float(np.mean(distances))

def print_metric_table(metrics):
    directions = {
        "PixCorr": "higher",
        "SSIM": "higher",
        "AlexNet(2)": "higher",
        "AlexNet(5)": "higher",
        "InceptionV3": "higher",
        "CLIP": "higher",
        "EffNet-B": "lower",
        "SwAV": "lower",
    }
    print("\nMetric              Value       Direction")
    print("-" * 48)
    for name, value in metrics.items():
        print(f"{name:<18} {value:>8.4f}    {directions[name]}")

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    keys, gt_images, rec_images = load_pairs(
        args.test_images,
        args.generated,
        args.image_size,
        args.generated_index,
    )

    metrics = {}
    per_image = {}

    pixcorr, pixcorr_scores = pixel_correlation(gt_images, rec_images)
    metrics["PixCorr"] = pixcorr
    per_image["PixCorr"] = pixcorr_scores

    ssim_value, ssim_scores = ssim_score(gt_images, rec_images)
    metrics["SSIM"] = ssim_value
    per_image["SSIM"] = ssim_scores

    from torchvision.models import AlexNet_Weights, alexnet

    alex_model = create_feature_extractor(
        alexnet(weights=AlexNet_Weights.IMAGENET1K_V1),
        return_nodes=["features.4", "features.11"],
    ).to(device)
    preprocess_alex = transforms.Compose(
        [
            transforms.Resize(
                256,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    gt_alex = extract_feature_extractor(
        alex_model,
        gt_images,
        preprocess_alex,
        "features.4",
        device,
        args.feature_batch_size,
    )
    rec_alex = extract_feature_extractor(
        alex_model,
        rec_images,
        preprocess_alex,
        "features.4",
        device,
        args.feature_batch_size,
    )
    metrics["AlexNet(2)"] = two_way_identification(gt_alex, rec_alex)

    gt_alex = extract_feature_extractor(
        alex_model,
        gt_images,
        preprocess_alex,
        "features.11",
        device,
        args.feature_batch_size,
    )
    rec_alex = extract_feature_extractor(
        alex_model,
        rec_images,
        preprocess_alex,
        "features.11",
        device,
        args.feature_batch_size,
    )
    metrics["AlexNet(5)"] = two_way_identification(gt_alex, rec_alex)
    del alex_model
    torch.cuda.empty_cache()

    from torchvision.models import Inception_V3_Weights, inception_v3

    inception_model = create_feature_extractor(
        inception_v3(weights=Inception_V3_Weights.DEFAULT),
        return_nodes=["avgpool"],
    ).to(device)
    preprocess_inception = transforms.Compose(
        [
            transforms.Resize(
                342,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    gt_inception = extract_feature_extractor(
        inception_model,
        gt_images,
        preprocess_inception,
        "avgpool",
        device,
        args.feature_batch_size,
    )
    rec_inception = extract_feature_extractor(
        inception_model,
        rec_images,
        preprocess_inception,
        "avgpool",
        device,
        args.feature_batch_size,
    )
    metrics["InceptionV3"] = two_way_identification(
        gt_inception,
        rec_inception,
    )
    del inception_model
    torch.cuda.empty_cache()

    try:
        import clip

        clip_model, _ = clip.load("ViT-L/14", device=device)
    except ModuleNotFoundError:
        import open_clip

        clip_model, _, _ = open_clip.create_model_and_transforms(
            "ViT-L-14",
            pretrained="openai",
            precision="fp32",
            device=device,
        )
        clip_model = clip_model.float().eval()
    preprocess_clip = transforms.Compose(
        [
            transforms.Resize(
                224,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ]
    )
    gt_clip = extract_clip(
        clip_model,
        gt_images,
        preprocess_clip,
        device,
        args.feature_batch_size,
    )
    rec_clip = extract_clip(
        clip_model,
        rec_images,
        preprocess_clip,
        device,
        args.feature_batch_size,
    )
    metrics["CLIP"] = two_way_identification(gt_clip, rec_clip)
    del clip_model
    torch.cuda.empty_cache()

    from torchvision.models import EfficientNet_B1_Weights, efficientnet_b1

    eff_model = create_feature_extractor(
        efficientnet_b1(weights=EfficientNet_B1_Weights.DEFAULT),
        return_nodes=["avgpool"],
    ).to(device)
    preprocess_eff = transforms.Compose(
        [
            transforms.Resize(
                255,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    gt_eff = extract_feature_extractor(
        eff_model,
        gt_images,
        preprocess_eff,
        "avgpool",
        device,
        args.feature_batch_size,
    )
    rec_eff = extract_feature_extractor(
        eff_model,
        rec_images,
        preprocess_eff,
        "avgpool",
        device,
        args.feature_batch_size,
    )
    metrics["EffNet-B"] = feature_correlation_distance(gt_eff, rec_eff)
    del eff_model
    torch.cuda.empty_cache()

    if not args.skip_swav:
        swav_model = torch.hub.load("facebookresearch/swav:main", "resnet50")
        swav_model = create_feature_extractor(
            swav_model,
            return_nodes=["avgpool"],
        ).to(device)
        preprocess_swav = transforms.Compose(
            [
                transforms.Resize(
                    224,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        gt_swav = extract_feature_extractor(
            swav_model,
            gt_images,
            preprocess_swav,
            "avgpool",
            device,
            args.feature_batch_size,
        )
        rec_swav = extract_feature_extractor(
            swav_model,
            rec_images,
            preprocess_swav,
            "avgpool",
            device,
            args.feature_batch_size,
        )
        metrics["SwAV"] = feature_correlation_distance(gt_swav, rec_swav)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "reconstruction_metrics.csv"
    pd.DataFrame(
        [{"Metric": name, "Value": value} for name, value in metrics.items()]
    ).to_csv(summary_path, index=False)

    details_path = output_dir / "reconstruction_metrics_per_image.json"
    details = {
        "classes": keys,
        "metrics": per_image,
    }
    with details_path.open("w", encoding="utf-8") as file:
        json.dump(details, file, ensure_ascii=True)

    print_metric_table(metrics)
    print(f"\nSummary saved to: {summary_path}")
    print(f"Per-image pixel/SSIM scores saved to: {details_path}")

if __name__ == "__main__":
    main()
