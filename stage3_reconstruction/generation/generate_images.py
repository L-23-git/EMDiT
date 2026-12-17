#!/usr/bin/env python3

import argparse
import json
import random
from pathlib import Path

import torch

from custom_pipeline import generate_ip_adapter_embeds

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-embeddings", required=True)
    parser.add_argument("--test-images", required=True)
    parser.add_argument("--sdxl", required=True)
    parser.add_argument("--ip-adapter", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--initial-latents", default=None)
    parser.add_argument(
        "--initial-latent-key",
        default="image_latent",
    )
    parser.add_argument(
        "--initial-latents-are-scaled",
        action="store_true",
    )
    parser.add_argument("--initial-strength", type=float, default=0.5)
    parser.add_argument("--num-per-class", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sdxl-steps", type=int, default=4)
    parser.add_argument("--ip-adapter-scale", type=float, default=2.5)
    parser.add_argument("--guidance-scale", type=float, default=0.0)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-offload", action="store_true")
    return parser.parse_args()

def load_embedding(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        for key in (
            "embeddings",
            "features",
            "eeg_features",
            "image_embeddings",
            "img_features",
        ):
            value = payload.get(key)
            if torch.is_tensor(value):
                payload = value
                break
        else:
            raise ValueError(
                f"Cannot find embedding tensor in {path}: {list(payload)}"
            )
    if not torch.is_tensor(payload):
        raise TypeError(f"Expected tensor in {path}")
    if payload.ndim == 3 and payload.shape[1] == 1:
        payload = payload[:, 0]
    if payload.ndim != 2 or payload.shape[1] != 1024:
        raise ValueError(
            f"Expected embeddings [N, 1024], got {tuple(payload.shape)}"
        )
    return payload.float()

def load_initial_latents(path, key):
    if path is None:
        return None
    if Path(path).suffix.lower() == ".npy":
        import numpy as np

        value = torch.from_numpy(
            np.load(path, allow_pickle=False).astype(
                np.float32,
                copy=False,
            )
        )
        metadata = {}
    else:
        metadata = torch.load(path, map_location="cpu", weights_only=True)
        if torch.is_tensor(metadata):
            value = metadata
        elif isinstance(metadata, dict):
            value = metadata.get(key)
            if value is None:
                for fallback in (
                    "predicted_image_latent",
                    "image_latent",
                    "latents",
                ):
                    if torch.is_tensor(metadata.get(fallback)):
                        value = metadata[fallback]
                        break
        else:
            raise TypeError(f"Unsupported latent payload in {path}")

    if not torch.is_tensor(value):
        raise ValueError(f"Cannot find initial latent '{key}' in {path}")
    if value.ndim == 5 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim != 4 or value.shape[1:] != (4, 64, 64):
        raise ValueError(
            f"Expected initial latents [N, 4, 64, 64], got {tuple(value.shape)}"
        )
    return value.float(), metadata

def get_class_names(test_images, expected):
    root = Path(test_images)
    names = sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if len(names) != expected:
        raise ValueError(
            f"Expected {expected} class directories, found {len(names)}"
        )
    return names

class ImageGenerator:
    def __init__(
        self,
        sdxl_path,
        ip_adapter_path,
        device,
        steps,
        ip_adapter_scale,
        guidance_scale,
        prompt,
        negative_prompt,
        cpu_offload,
    ):
        from diffusers import DiffusionPipeline

        self.device = device
        self.dtype = torch.float16
        self.steps = steps
        self.guidance_scale = guidance_scale
        self.prompt = prompt
        self.negative_prompt = negative_prompt

        pipe = DiffusionPipeline.from_pretrained(
            sdxl_path,
            torch_dtype=self.dtype,
            variant="fp16",
            local_files_only=True,
        )
        pipe.generate_ip_adapter_embeds = generate_ip_adapter_embeds.__get__(
            pipe
        )
        pipe.load_ip_adapter(
            ip_adapter_path,
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl_vit-h.safetensors",
            image_encoder_folder=None,
            torch_dtype=self.dtype,
            local_files_only=True,
        )
        pipe.set_ip_adapter_scale(ip_adapter_scale)

        if cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)
        self.pipe = pipe

    @torch.no_grad()
    def generate(
        self,
        embeddings,
        initial_latents,
        initial_strength,
        initial_latents_are_scaled,
        generator,
    ):
        embeddings = embeddings.to(self.device, dtype=self.dtype)
        prompt = [self.prompt] * embeddings.shape[0]
        kwargs = {
            "prompt": prompt,
            "ip_adapter_embeds": embeddings,
            "num_inference_steps": self.steps,
            "guidance_scale": self.guidance_scale,
            "generator": generator,
        }
        if self.negative_prompt:
            kwargs["negative_prompt"] = (
                [self.negative_prompt] * embeddings.shape[0]
            )

        if initial_latents is not None:
            latents = initial_latents.to(
                self.device,
                dtype=self.dtype,
            )
            if not initial_latents_are_scaled:
                latents = latents * self.pipe.vae.config.scaling_factor
            kwargs["latents"] = latents
            kwargs["img2img_strength"] = initial_strength

        return self.pipe.generate_ip_adapter_embeds(**kwargs).images

def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    embeddings = load_embedding(args.image_embeddings)
    initial_payload = load_initial_latents(
        args.initial_latents,
        args.initial_latent_key,
    )
    if initial_payload is None:
        initial_latents = None
        initial_metadata = {}
    else:
        initial_latents, initial_metadata = initial_payload
        if len(initial_latents) != len(embeddings):
            raise ValueError(
                "Initial latent count must match embedding count: "
                f"{len(initial_latents)} vs {len(embeddings)}"
            )

    class_names = get_class_names(
        args.test_images,
        len(embeddings),
    )
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    generator = ImageGenerator(
        sdxl_path=args.sdxl,
        ip_adapter_path=args.ip_adapter,
        device=device,
        steps=args.sdxl_steps,
        ip_adapter_scale=args.ip_adapter_scale,
        guidance_scale=args.guidance_scale,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        cpu_offload=args.cpu_offload,
    )

    all_embeddings = embeddings.repeat_interleave(
        args.num_per_class,
        dim=0,
    )
    all_latents = (
        initial_latents.repeat_interleave(args.num_per_class, dim=0)
        if initial_latents is not None
        else None
    )
    torch_generator = torch.Generator(device=device).manual_seed(
        args.seed + 1
    )

    mode = (
        "initial_latent_ip_adapter"
        if initial_latents is not None
        else "ip_adapter"
    )
    print(f"Mode: {mode}")
    print(f"Embeddings: {tuple(embeddings.shape)}")
    if initial_latents is not None:
        print(f"Initial latents: {tuple(initial_latents.shape)}")
        print(f"Initial strength: {args.initial_strength}")
        print(
            "Initial latents already scaled: "
            f"{args.initial_latents_are_scaled}"
        )
    print(
        f"Generating {len(all_embeddings)} images "
        f"({len(class_names)} classes x {args.num_per_class})"
    )

    for start in range(0, len(all_embeddings), args.batch_size):
        end = min(start + args.batch_size, len(all_embeddings))
        latent_batch = (
            all_latents[start:end] if all_latents is not None else None
        )
        images = generator.generate(
            all_embeddings[start:end],
            latent_batch,
            args.initial_strength,
            args.initial_latents_are_scaled,
            torch_generator,
        )

        for offset, image in enumerate(images):
            flat_index = start + offset
            class_index = flat_index // args.num_per_class
            image_index = flat_index % args.num_per_class
            class_dir = output_root / class_names[class_index]
            class_dir.mkdir(parents=True, exist_ok=True)
            image.save(class_dir / f"{image_index:02d}.png")

        print(f"Generated {end}/{len(all_embeddings)}")

    metadata = {
        "mode": mode,
        "image_embeddings": str(Path(args.image_embeddings).resolve()),
        "test_images": str(Path(args.test_images).resolve()),
        "initial_latents": (
            str(Path(args.initial_latents).resolve())
            if args.initial_latents
            else None
        ),
        "initial_latent_key": args.initial_latent_key,
        "initial_latents_are_scaled": args.initial_latents_are_scaled,
        "initial_strength": args.initial_strength,
        "num_per_class": args.num_per_class,
        "sdxl_steps": args.sdxl_steps,
        "ip_adapter_scale": args.ip_adapter_scale,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "initial_payload_metadata": {
            key: value
            for key, value in initial_metadata.items()
            if isinstance(value, (str, int, float, bool, type(None)))
        },
    }
    (output_root / "generation_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(f"Images saved to: {output_root}")

if __name__ == "__main__":
    main()
