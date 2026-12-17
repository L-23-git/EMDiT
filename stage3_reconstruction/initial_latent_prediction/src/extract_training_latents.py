#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from diffusers import AutoencoderKL
from tqdm import tqdm

from common import require_file, write_json

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--vae-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject-tag", type=str, required=True)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()

def detect_variant(vae_dir: Path) -> str | None:
    weights = [
        *vae_dir.glob("*.safetensors"),
        *vae_dir.glob("*.bin"),
    ]
    if not weights:
        raise FileNotFoundError(
            f"No .safetensors or .bin weights found in {vae_dir}"
        )
    if any(".fp16." in path.name for path in weights):
        return "fp16"
    return None

def main() -> int:
    args = parse_args()
    if args.image_size <= 0 or args.image_size % 8 != 0:
        raise ValueError("image-size must be positive and divisible by 8")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")

    images_path = require_file(args.images)
    if not args.vae_dir.is_dir():
        raise FileNotFoundError(f"VAE directory does not exist: {args.vae_dir}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    images = np.load(images_path, mmap_mode="r")
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(
            f"{images_path}: expected (N, H, W, 3), got {images.shape}"
        )

    variant = detect_variant(args.vae_dir)
    vae = AutoencoderKL.from_pretrained(
        args.vae_dir,
        torch_dtype=torch.float32,
        variant=variant,
        local_files_only=True,
    ).to("cuda")
    vae.eval()

    latent_channels = int(vae.config.latent_channels)
    latent_height = args.image_size // 8
    latent_width = args.image_size // 8
    latent_shape = (
        len(images),
        latent_channels,
        latent_height,
        latent_width,
    )

    output_path = output_dir / "train_latents.npy"
    latents = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=latent_shape,
    )

    scaling_factor = float(vae.config.scaling_factor)

    with torch.inference_mode():
        for start in tqdm(
            range(0, len(images), args.batch_size),
            desc="Encoding training images",
        ):
            end = min(start + args.batch_size, len(images))

            batch = torch.from_numpy(
                np.array(images[start:end], copy=True)
            ).permute(0, 3, 1, 2).float()
            batch = batch / 127.5 - 1.0
            batch = functional.interpolate(
                batch,
                size=(args.image_size, args.image_size),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).to(device="cuda", dtype=torch.float32)

            latent = (
                vae.encode(batch).latent_dist.mode()
                * scaling_factor
            )
            if not torch.isfinite(latent).all():
                raise RuntimeError(
                    f"VAE produced NaN or Inf at samples {start}:{end}"
                )

            latents[start:end] = latent.cpu().numpy()
            if (start // args.batch_size) % 20 == 0:
                latents.flush()

    latents.flush()
    del latents

    summary_path = output_dir / "train_latents_summary.json"
    summary = {
        "source_images": str(images_path),
        "subject": args.subject_tag,
        "vae_dir": str(args.vae_dir),
        "vae_precision": "float32",
        "vae_variant": variant,
        "image_size": args.image_size,
        "scaling_factor": scaling_factor,
        "latent_shape": list(latent_shape),
        "training_data_only": True,
        "output": str(output_path),
    }
    write_json(summary_path, summary)

    print(
        json.dumps(
            {
                "latents": list(latent_shape),
                "summary": str(summary_path),
            }
        )
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
