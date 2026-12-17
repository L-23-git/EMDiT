#!/usr/bin/env python3

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .model import MODALITIES, MMDiTPrior
from .scheduler import DDPMSchedulerLite
from .utils import load_tensor, predict_x0, semantic_objective, split_indices

TASKS = {
    "eeg_to_image": {
        "targets": (1,),
        "conditions": (0,),
    },
    "eeg_to_text": {
        "targets": (2,),
        "conditions": (0,),
    },
    "eeg_to_image_text": {
        "targets": (1, 2),
        "conditions": (0,),
    },
    "image_to_eeg": {
        "targets": (0,),
        "conditions": (1,),
    },
    "text_to_eeg": {
        "targets": (0,),
        "conditions": (2,),
    },
    "image_text_to_eeg": {
        "targets": (0,),
        "conditions": (1, 2),
    },
    "text_to_image": {
        "targets": (1,),
        "conditions": (2,),
    },
    "image_to_text": {
        "targets": (2,),
        "conditions": (1,),
    },
    "eeg_text_to_image": {
        "targets": (1,),
        "conditions": (0, 2),
    },
}

DEFAULT_TASKS = (
    "eeg_to_image",
    "eeg_to_text",
    "eeg_to_image_text",
    "image_to_eeg",
    "text_to_eeg",
    "image_text_to_eeg",
)

class ModelEMA:
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema_parameter, parameter in zip(
            self.module.parameters(),
            model.parameters(),
        ):
            ema_parameter.mul_(self.decay).add_(
                parameter.detach(),
                alpha=1.0 - self.decay,
            )
        for ema_buffer, buffer in zip(
            self.module.buffers(),
            model.buffers(),
        ):
            ema_buffer.copy_(buffer)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eeg-embeddings",
        nargs="+",
        default=[
            "/EMDiT/sub-08/ATM_S_eeg_features_sub-08_train.pt"
        ],
    )
    parser.add_argument(
        "--subject-ids",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Subject embedding ID for each --eeg-embeddings entry. "
            "Defaults to 0..N-1."
        ),
    )
    parser.add_argument(
        "--validation-subject-index",
        type=int,
        default=-1,
        help=(
            "Index into --eeg-embeddings used for validation. "
            "-1 selects the last subject."
        ),
    )
    parser.add_argument(
        "--clip-embeddings",
        default="/EMDiT/ViT-H-14_features_train.pt",
    )
    parser.add_argument(
        "--text-embeddings",
        default="/EMDiT/captions/qwen_caption_text_features.pt",
    )
    parser.add_argument(
        "--text-feature-key",
        choices=("mean", "object", "scene", "detail"),
        default="mean",
    )
    parser.add_argument(
        "--output",
        default="/EMDiT/outputs/mm_dit_prior/best.pt",
    )
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help="Warm-start model weights from an MM-DiT checkpoint",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=tuple(TASKS),
        default=list(DEFAULT_TASKS),
        help="Task subset used for training and validation",
    )
    parser.add_argument("--clip-repeat", type=int, default=4)
    parser.add_argument(
        "--split-level",
        choices=("image", "class"),
        default="class",
    )
    parser.add_argument("--images-per-class", type=int, default=10)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--train-all", action="store_true")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--condition-dropout", type=float, default=0.1)
    parser.add_argument(
        "--text-condition-dropout",
        type=float,
        default=0.0,
        help=(
            "Additional probability of dropping only the text condition. "
            "Useful for eeg_text_to_image so the image branch also learns "
            "an EEG-only fallback."
        ),
    )
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Disable validation-loss early stopping",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Save an additional checkpoint every N epochs",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="Enable EMA when greater than zero",
    )
    parser.add_argument("--semantic-loss-weight", type=float, default=0.5)
    parser.add_argument(
        "--normalize-noise-loss",
        action="store_true",
        help="Normalize each modality noise MSE by target variance",
    )
    parser.add_argument(
        "--infonce-relative-weight",
        type=float,
        default=0.2,
    )
    parser.add_argument("--infonce-temperature", type=float, default=0.07)
    parser.add_argument("--semantic-min-alpha", type=float, default=0.1)

    parser.add_argument("--task-weight-eeg-image", type=float, default=0.35)
    parser.add_argument("--task-weight-eeg-text", type=float, default=0.15)
    parser.add_argument(
        "--task-weight-eeg-image-text",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--task-weight-image-eeg",
        type=float,
        default=0.20,
    )
    parser.add_argument("--task-weight-text-eeg", type=float, default=0.05)
    parser.add_argument(
        "--task-weight-image-text-eeg",
        type=float,
        default=0.15,
    )
    parser.add_argument(
        "--task-weight-text-image",
        type=float,
        default=0.125,
    )
    parser.add_argument(
        "--task-weight-image-text",
        type=float,
        default=0.125,
    )
    parser.add_argument(
        "--task-weight-eeg-text-image",
        type=float,
        default=0.125,
    )

    parser.add_argument("--eeg-tokens", type=int, default=8)
    parser.add_argument("--image-tokens", type=int, default=8)
    parser.add_argument("--text-tokens", type=int, default=8)
    parser.add_argument("--token-dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--time-embed-dim", type=int, default=256)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--shared-blocks",
        action="store_true",
        help="Share QKV, MLP, and AdaLN parameters across modalities",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=0)
    return parser.parse_args()

def load_text_features(path, key):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    feature_key = f"text_{key}"
    if feature_key not in payload:
        raise ValueError(
            f"Missing {feature_key} in {path}; available={list(payload)}"
        )
    return payload[feature_key].float().contiguous()

def repeat_to_length(tensor, target_length, clip_repeat, name):
    if len(tensor) == target_length:
        return tensor
    if len(tensor) * clip_repeat == target_length:
        return tensor.repeat_interleave(clip_repeat, dim=0)
    raise ValueError(
        f"{name} count mismatch: {len(tensor)} vs {target_length}"
    )

def load_multisubject_features(
    eeg_paths,
    image_source,
    text_source,
    clip_repeat,
    subject_ids,
):
    if len(eeg_paths) != len(subject_ids):
        raise ValueError(
            "--eeg-embeddings and --subject-ids must have the same length"
        )

    eeg_parts = []
    image_parts = []
    text_parts = []
    id_parts = []
    sample_counts = []

    for subject_id, eeg_path in zip(subject_ids, eeg_paths):
        eeg_part = load_tensor(eeg_path)
        image_part = repeat_to_length(
            image_source,
            len(eeg_part),
            clip_repeat,
            "image",
        )
        text_part = repeat_to_length(
            text_source,
            len(eeg_part),
            clip_repeat,
            "text",
        )
        eeg_parts.append(eeg_part)
        image_parts.append(image_part)
        text_parts.append(text_part)
        id_parts.append(
            torch.full(
                (len(eeg_part),),
                int(subject_id),
                dtype=torch.long,
            )
        )
        sample_counts.append(len(eeg_part))

    eeg = torch.cat(eeg_parts, dim=0)
    image = torch.cat(image_parts, dim=0)
    text = torch.cat(text_parts, dim=0)
    subject_tensor = torch.cat(id_parts, dim=0)
    return eeg, image, text, subject_tensor, sample_counts

def multisubject_split(
    sample_counts,
    clip_repeat,
    images_per_class,
    val_ratio,
    seed,
    split_level,
    validation_subject_index,
):
    train_indices = []
    val_indices = []
    offset = 0

    for subject_index, sample_count in enumerate(sample_counts):
        subject_train, subject_val = split_indices(
            sample_count,
            clip_repeat,
            images_per_class,
            val_ratio,
            seed,
            split_level,
        )
        subject_train = subject_train + offset
        subject_val = subject_val + offset

        if subject_index == validation_subject_index:
            train_indices.append(subject_train)
            val_indices.append(subject_val)
        else:
            train_indices.append(subject_train)
        offset += sample_count

    return (
        torch.cat(train_indices, dim=0),
        torch.cat(val_indices, dim=0),
    )

def task_weight(args, task_name):
    return {
        "eeg_to_image": args.task_weight_eeg_image,
        "eeg_to_text": args.task_weight_eeg_text,
        "eeg_to_image_text": args.task_weight_eeg_image_text,
        "image_to_eeg": args.task_weight_image_eeg,
        "text_to_eeg": args.task_weight_text_eeg,
        "image_text_to_eeg": args.task_weight_image_text_eeg,
        "text_to_image": args.task_weight_text_image,
        "image_to_text": args.task_weight_image_text,
        "eeg_text_to_image": args.task_weight_eeg_text_image,
    }[task_name]

def sample_noise(target, generator=None):
    if generator is None:
        return torch.randn_like(target)
    return torch.randn(
        target.shape,
        generator=generator,
    ).to(target.device)

def sample_timesteps(batch_size, num_steps, device, generator=None):
    if generator is None:
        return torch.randint(
            0,
            num_steps,
            (batch_size,),
            device=device,
        )
    return torch.randint(
        0,
        num_steps,
        (batch_size,),
        generator=generator,
    ).to(device)

def task_loss(
    model,
    scheduler,
    features,
    subject_ids,
    task_name,
    args,
    generator=None,
    condition_dropout=0.0,
):
    task = TASKS[task_name]
    batch_size = features.shape[0]
    device = features.device
    num_modalities = len(MODALITIES)

    present_mask = torch.zeros(
        batch_size,
        num_modalities,
        dtype=torch.bool,
        device=device,
    )
    target_mask = torch.zeros_like(present_mask)
    for index in task["targets"]:
        present_mask[:, index] = True
        target_mask[:, index] = True
    for index in task["conditions"]:
        present_mask[:, index] = True
    if condition_dropout and torch.rand(1, device=device).item() < condition_dropout:
        for index in task["conditions"]:
            present_mask[:, index] = False
    elif (
        args.text_condition_dropout > 0
        and 2 in task["conditions"]
        and torch.rand(1, device=device).item()
        < args.text_condition_dropout
    ):
        present_mask[:, 2] = False

    noise = sample_noise(features, generator)
    timesteps = sample_timesteps(
        batch_size,
        scheduler.num_train_timesteps,
        device,
        generator,
    )
    noisy = features.clone()
    model_input = torch.zeros_like(features)
    for index in task["conditions"]:
        model_input[:, index] = features[:, index]
    for index in task["targets"]:
        noisy[:, index] = scheduler.add_noise(
            features[:, index],
            noise[:, index],
            timesteps,
        )
        model_input[:, index] = noisy[:, index]

    prediction = model(
        model_input,
        present_mask,
        target_mask,
        timesteps,
        subject_ids=subject_ids,
    )
    mask = scheduler.alphas_cumprod[timesteps] >= args.semantic_min_alpha
    semantic_samples = int(mask.sum())
    target_losses = []
    noise_losses = []
    semantic_losses = []

    for index in task["targets"]:
        noise_loss = F.mse_loss(
            prediction[:, index],
            noise[:, index],
        )
        if args.normalize_noise_loss:
            target_scale = (
                features[:, index]
                .detach()
                .pow(2)
                .sum(dim=-1)
                .mean()
                .clamp_min(1e-6)
            )
            noise_loss = noise_loss / target_scale
        semantic_loss = prediction.new_zeros(())
        if mask.any():
            predicted_x0 = predict_x0(
                scheduler,
                noisy[:, index],
                prediction[:, index],
                timesteps,
            )
            semantic_loss = semantic_objective(
                predicted_x0[mask],
                features[mask, index],
                "both",
                args.infonce_temperature,
                args.infonce_relative_weight,
            )
        noise_losses.append(noise_loss)
        semantic_losses.append(semantic_loss)
        target_losses.append(
            noise_loss
            + args.semantic_loss_weight * semantic_loss
        )

    loss = torch.stack(target_losses).mean()
    loss = loss * task_weight(args, task_name)
    return {
        "loss": loss,
        "noise": torch.stack(noise_losses).mean(),
        "semantic": torch.stack(semantic_losses).mean(),
        "semantic_samples": semantic_samples,
    }

def evaluate(model, scheduler, loader, device, args):
    model.eval()
    task_names = args.tasks
    total = 0.0
    total_weight = 0.0
    generator = torch.Generator(device="cpu").manual_seed(12345)
    with torch.no_grad():
        for task_name in task_names:
            weight = task_weight(args, task_name)
            task_total = 0.0
            samples = 0
            for batch in loader:
                features = batch[0].to(device)
                subject_batch = batch[1].to(device)
                losses = task_loss(
                    model,
                    scheduler,
                    features,
                    subject_batch,
                    task_name,
                    args,
                    generator=generator,
                    condition_dropout=0.0,
                )
                task_total += float(losses["loss"]) * features.shape[0]
                samples += features.shape[0]
            total += task_total
            total_weight += weight * samples
    model.train()
    return total / max(total_weight, 1.0)

def main():
    args = parse_args()
    if args.train_all:
        args.val_ratio = 0.0
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    eeg_paths = list(args.eeg_embeddings)
    subject_ids = (
        list(args.subject_ids)
        if args.subject_ids is not None
        else list(range(len(eeg_paths)))
    )
    image_source = load_tensor(
        args.clip_embeddings,
        preferred_key="img_features",
    )
    text_source = load_text_features(
        args.text_embeddings,
        args.text_feature_key,
    )
    if len(image_source) != len(text_source):
        raise ValueError(
            "Image/text counts differ: "
            f"{len(image_source)} vs {len(text_source)}"
        )

    eeg, image, text, subject_tensor, sample_counts = (
        load_multisubject_features(
            eeg_paths,
            image_source,
            text_source,
            args.clip_repeat,
            subject_ids,
        )
    )
    features = torch.stack([eeg, image, text], dim=1)

    validation_subject_index = args.validation_subject_index
    if validation_subject_index < 0:
        validation_subject_index = len(eeg_paths) - 1
    if not 0 <= validation_subject_index < len(eeg_paths):
        raise ValueError(
            "--validation-subject-index is out of range"
        )

    train_indices, val_indices = multisubject_split(
        sample_counts,
        args.clip_repeat,
        args.images_per_class,
        args.val_ratio,
        args.seed,
        args.split_level,
        validation_subject_index,
    )
    train_dataset = TensorDataset(
        features[train_indices],
        subject_tensor[train_indices],
    )
    val_dataset = TensorDataset(
        features[val_indices],
        subject_tensor[val_indices],
    )
    train_all = len(val_dataset) == 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=not train_all,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        if len(val_dataset)
        else None
    )

    model = MMDiTPrior(
        embed_dim=eeg.shape[-1],
        num_subjects=max(10, max(subject_ids) + 1),
        eeg_tokens=args.eeg_tokens,
        image_tokens=args.image_tokens,
        text_tokens=args.text_tokens,
        token_dim=args.token_dim,
        depth=args.depth,
        heads=args.heads,
        time_embed_dim=args.time_embed_dim,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        shared_blocks=args.shared_blocks,
    ).to(device)
    if args.init_checkpoint:
        initial = torch.load(
            args.init_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        if (
            not isinstance(initial, dict)
            or initial.get("format") not in {
                "mm_dit_prior_v1",
                "mm_dit_prior_multisubject_v1",
            }
        ):
            raise ValueError(
                "init checkpoint must have an MM-DiT prior format"
            )
        initial_shared = bool(
            initial.get("config", {}).get("shared_blocks", False)
        )
        if initial_shared != args.shared_blocks:
            raise ValueError(
                "init checkpoint and --shared-blocks must use the same "
                "architecture"
            )
        model.load_state_dict(initial["state_dict"])
        print(f"Warm-started model from: {args.init_checkpoint}")
    scheduler = DDPMSchedulerLite()
    scheduler.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_steps = len(train_loader) * args.epochs
    scheduler_lr = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.learning_rate,
        total_steps=total_steps,
        pct_start=min(args.warmup_steps / max(total_steps, 1), 0.3),
    )
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_path.parent / "training_log.csv"
    last_path = output_path.parent / "last.pt"
    best_loss = float("inf")
    patience_counter = 0
    global_step = 0
    start_time = time.time()

    print(json.dumps(model.config, indent=2))
    print(
        f"Train samples: {len(train_dataset)} | "
        f"Validation samples: {len(val_dataset)} | "
        f"Parameters: {sum(p.numel() for p in model.parameters()):,}"
    )

    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "step",
                "task",
                "train_loss",
                "train_noise",
                "train_semantic",
                "val_loss",
                "lr",
                "seconds",
            ],
        )
        writer.writeheader()
        stop = False

        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = 0.0
            noise_sum = 0.0
            semantic_sum = 0.0
            batches = 0
            last_task = ""
            for batch in train_loader:
                features_batch = batch[0].to(device, non_blocking=True)
                subject_batch = batch[1].to(device, non_blocking=True)
                last_task = random.choice(args.tasks)
                losses = task_loss(
                    model,
                    scheduler,
                    features_batch,
                    subject_batch,
                    last_task,
                    args,
                    condition_dropout=args.condition_dropout,
                )
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.gradient_clip,
                )
                optimizer.step()
                scheduler_lr.step()
                if ema is not None:
                    ema.update(model)

                loss_sum += float(losses["loss"].detach())
                noise_sum += float(losses["noise"].detach())
                semantic_sum += float(losses["semantic"].detach())
                batches += 1
                global_step += 1
                if args.max_steps and global_step >= args.max_steps:
                    stop = True
                    break

            train_loss = loss_sum / max(batches, 1)
            train_noise = noise_sum / max(batches, 1)
            train_semantic = semantic_sum / max(batches, 1)
            evaluation_model = ema.module if ema is not None else model
            val_loss = (
                evaluate(evaluation_model, scheduler, val_loader, device, args)
                if val_loader is not None
                else None
            )
            selection_loss = train_loss if train_all else val_loss
            lr = optimizer.param_groups[0]["lr"]
            seconds = time.time() - start_time
            writer.writerow(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "task": last_task,
                    "train_loss": f"{train_loss:.8f}",
                    "train_noise": f"{train_noise:.8f}",
                    "train_semantic": f"{train_semantic:.8f}",
                    "val_loss": (
                        f"{val_loss:.8f}"
                        if val_loss is not None
                        else "N/A"
                    ),
                    "lr": f"{lr:.8e}",
                    "seconds": f"{seconds:.2f}",
                }
            )
            file.flush()
            print(
                f"Epoch {epoch}/{args.epochs} | "
                f"step={global_step} | "
                f"task={last_task} | "
                f"train={train_loss:.6f} | "
                f"val={val_loss:.6f}"
                if val_loss is not None
                else
                f"Epoch {epoch}/{args.epochs} | "
                f"step={global_step} | "
                f"task={last_task} | train={train_loss:.6f} | val=N/A"
            )

            checkpoint = {
                "format": "mm_dit_prior_multisubject_v1",
                "state_dict": model.state_dict(),
                "config": model.config,
                "epoch": epoch,
                "step": global_step,
                "val_loss": val_loss,
                "tasks": {
                    name: TASKS[name] for name in args.tasks
                },
                "task_weights": {
                    name: task_weight(args, name) for name in args.tasks
                },
                "training": {
                    "text_feature_key": args.text_feature_key,
                    "semantic_loss_weight": args.semantic_loss_weight,
                    "normalize_noise_loss": args.normalize_noise_loss,
                    "ema_decay": args.ema_decay,
                    "infonce_relative_weight": (
                        args.infonce_relative_weight
                    ),
                    "infonce_temperature": args.infonce_temperature,
                    "semantic_min_alpha": args.semantic_min_alpha,
                    "condition_dropout": args.condition_dropout,
                    "text_condition_dropout": (
                        args.text_condition_dropout
                    ),
                },
                "data": {
                    "eeg_embeddings": [
                        str(path) for path in args.eeg_embeddings
                    ],
                    "subject_ids": subject_ids,
                    "validation_subject_index": (
                        validation_subject_index
                    ),
                    "clip_embeddings": str(args.clip_embeddings),
                    "text_embeddings": str(args.text_embeddings),
                },
                "scheduler": {
                    "name": "DDPMSchedulerLite",
                    "num_train_timesteps": scheduler.num_train_timesteps,
                },
            }
            torch.save(checkpoint, last_path)
            if (
                args.checkpoint_every > 0
                and epoch % args.checkpoint_every == 0
            ):
                snapshot_path = (
                    output_path.parent
                    / f"checkpoint_epoch_{epoch:04d}.pt"
                )
                snapshot = dict(checkpoint)
                snapshot["state_dict"] = evaluation_model.state_dict()
                snapshot["ema"] = ema is not None
                torch.save(snapshot, snapshot_path)
            if selection_loss < best_loss:
                best_loss = selection_loss
                patience_counter = 0
                best_checkpoint = dict(checkpoint)
                best_checkpoint["state_dict"] = evaluation_model.state_dict()
                best_checkpoint["ema"] = ema is not None
                torch.save(best_checkpoint, output_path)
                print(f"New best validation loss: {best_loss:.6f}")
            elif not train_all:
                patience_counter += 1
                if (
                    not args.no_early_stopping
                    and patience_counter >= args.patience
                ):
                    print("Early stopping triggered")
                    stop = True
            if stop:
                break

    print(f"Best validation loss: {best_loss:.8f}")
    print(f"Best checkpoint: {output_path}")
    print(f"Last checkpoint: {last_path}")
    print(f"Training log: {log_path}")

if __name__ == "__main__":
    main()
