#!/usr/bin/env python3

import argparse

import torch
import torch.nn.functional as F

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--clip-repeat", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=4096)
    return parser.parse_args()

def load_payload(path):
    return torch.load(path, map_location="cpu", weights_only=True)

def describe_payload(name, payload):
    print(f"\n[{name}] {type(payload).__name__}")
    if isinstance(payload, torch.Tensor):
        print(
            f"  tensor: shape={tuple(payload.shape)} "
            f"dtype={payload.dtype}"
        )
        return
    if not isinstance(payload, dict):
        print(f"  value: {type(payload)}")
        return

    print(f"  keys: {list(payload)}")
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            print(
                f"  {key}: shape={tuple(value.shape)} "
                f"dtype={value.dtype}"
            )

def choose_tensor(payload, preferred_keys, name):
    if isinstance(payload, torch.Tensor):
        return payload
    if not isinstance(payload, dict):
        raise TypeError(f"{name} payload must be a tensor or dict")
    for key in preferred_keys:
        value = payload.get(key)
        if isinstance(value, torch.Tensor):
            return value
    tensors = [
        value for value in payload.values() if isinstance(value, torch.Tensor)
    ]
    if len(tensors) == 1:
        return tensors[0]
    raise ValueError(
        f"Cannot select {name} tensor. "
        f"Preferred keys={preferred_keys}, available={list(payload)}"
    )

def print_stats(name, tensor):
    sample = tensor[: min(len(tensor), 2048)].float()
    norms = sample.norm(dim=-1)
    print(
        f"{name}: shape={tuple(tensor.shape)} "
        f"dtype={tensor.dtype} "
        f"finite={bool(torch.isfinite(sample).all())} "
        f"mean={sample.mean().item():.6f} "
        f"std={sample.std().item():.6f} "
        f"norm_mean={norms.mean().item():.4f} "
        f"norm_min={norms.min().item():.4f} "
        f"norm_max={norms.max().item():.4f}"
    )

def repeated_alignment(left, right, repeat, max_samples):
    if len(right) * repeat != len(left):
        raise ValueError(
            f"Cannot repeat {len(right)} values to {len(left)} with "
            f"repeat={repeat}"
        )
    right_repeated = right.repeat_interleave(repeat, dim=0)
    count = min(len(left), max_samples)
    left_sample = left[:count].float()
    right_sample = right_repeated[:count].float()
    return F.cosine_similarity(left_sample, right_sample, dim=-1)

def main():
    args = parse_args()
    eeg_payload = load_payload(args.eeg)
    image_payload = load_payload(args.image)
    text_payload = load_payload(args.text)

    describe_payload("EEG", eeg_payload)
    describe_payload("IMAGE", image_payload)
    describe_payload("TEXT", text_payload)

    eeg = choose_tensor(
        eeg_payload,
        ("eeg_features", "features", "embeddings"),
        "EEG",
    )
    image = choose_tensor(
        image_payload,
        ("img_features", "image_features", "features", "embeddings"),
        "image",
    )
    text = choose_tensor(
        text_payload,
        ("text_object", "text_mean", "text_features", "embeddings"),
        "text",
    )

    print("\nSelected tensors:")
    print_stats("EEG", eeg)
    print_stats("IMAGE", image)
    print_stats("TEXT", text)

    print("\nCount checks:")
    print(f"EEG count:   {len(eeg)}")
    print(f"Image count: {len(image)}")
    print(f"Text count:  {len(text)}")
    print(
        f"Image x {args.clip_repeat}: "
        f"{len(image) * args.clip_repeat}"
    )
    print(
        "EEG equals repeated image:",
        len(eeg) == len(image) * args.clip_repeat,
    )
    print("Image equals text:", len(image) == len(text))
    print(
        "Dimensions equal:",
        eeg.shape[-1] == image.shape[-1] == text.shape[-1],
    )

    if len(eeg) == len(image) * args.clip_repeat:
        eeg_image = repeated_alignment(
            eeg,
            image,
            args.clip_repeat,
            args.max_samples,
        )
        eeg_text = repeated_alignment(
            eeg,
            text,
            args.clip_repeat,
            args.max_samples,
        )
        print("\nAlignment checks:")
        print(
            "EEG-image cosine mean:",
            f"{eeg_image.mean().item():.6f}",
        )
        print(
            "EEG-text cosine mean:",
            f"{eeg_text.mean().item():.6f}",
        )

    if len(image) == len(text):
        image_text = F.cosine_similarity(
            image[: args.max_samples].float(),
            text[: args.max_samples].float(),
            dim=-1,
        )
        print(
            "Image-text cosine mean:",
            f"{image_text.mean().item():.6f}",
        )

if __name__ == "__main__":
    main()
