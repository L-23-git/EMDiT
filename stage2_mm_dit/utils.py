
from pathlib import Path

import torch
import torch.nn.functional as F

def load_tensor(path, preferred_key=None):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(value, dict):
        if preferred_key is not None and preferred_key in value:
            value = value[preferred_key]
        else:
            tensor_values = [
                item
                for item in value.values()
                if isinstance(item, torch.Tensor)
            ]
            if len(tensor_values) != 1:
                raise ValueError(
                    f"Cannot choose a tensor from {path}: keys={list(value)}"
                )
            value = tensor_values[0]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Expected a tensor in {path}, got {type(value)}")
    if value.ndim != 2:
        raise ValueError(
            f"Expected a 2D tensor in {path}, got {tuple(value.shape)}"
        )
    return value.float().contiguous()

def split_indices(
    num_samples,
    trials_per_image,
    images_per_class,
    val_ratio,
    seed,
    split_level,
):
    if num_samples % trials_per_image:
        raise ValueError(
            "The number of samples is not divisible by clip-repeat"
        )
    num_images = num_samples // trials_per_image
    generator = torch.Generator().manual_seed(seed)

    if val_ratio <= 0:
        train_indices = torch.arange(num_samples, dtype=torch.long)
        val_indices = torch.empty(0, dtype=torch.long)
        return train_indices, val_indices

    if split_level == "class":
        if num_images % images_per_class:
            raise ValueError(
                "The number of images is not divisible by "
                "--images-per-class"
            )
        num_classes = num_images // images_per_class
        permutation = torch.randperm(num_classes, generator=generator)
        val_classes = max(1, int(num_classes * val_ratio))
        val_class_ids = permutation[:val_classes]
        train_class_ids = permutation[val_classes:]
        image_offsets = torch.arange(images_per_class)
        val_image_ids = (
            val_class_ids[:, None] * images_per_class
            + image_offsets[None]
        ).reshape(-1)
        train_image_ids = (
            train_class_ids[:, None] * images_per_class
            + image_offsets[None]
        ).reshape(-1)
    else:
        permutation = torch.randperm(num_images, generator=generator)
        val_images = max(1, int(num_images * val_ratio))
        val_image_ids = permutation[:val_images]
        train_image_ids = permutation[val_images:]

    trial_offsets = torch.arange(trials_per_image)
    train_indices = (
        train_image_ids[:, None] * trials_per_image
        + trial_offsets[None]
    ).reshape(-1)
    val_indices = (
        val_image_ids[:, None] * trials_per_image
        + trial_offsets[None]
    ).reshape(-1)
    return train_indices, val_indices

def predict_x0(scheduler, noisy_target, prediction, timesteps):
    sqrt_alpha = scheduler.sqrt_alphas_cumprod[timesteps][:, None]
    sqrt_one_minus_alpha = scheduler.sqrt_one_minus_alphas_cumprod[
        timesteps
    ][:, None]
    return (
        noisy_target - sqrt_one_minus_alpha * prediction
    ) / sqrt_alpha

def semantic_objective(
    predicted_x0,
    target,
    loss_type,
    temperature,
    infonce_relative_weight,
):
    if loss_type == "none":
        return predicted_x0.new_zeros(())

    predicted_norm = F.normalize(predicted_x0, dim=1)
    target_norm = F.normalize(target, dim=1)
    cosine_loss = 1.0 - F.cosine_similarity(
        predicted_x0,
        target,
        dim=1,
    ).mean()

    if loss_type == "cosine":
        return cosine_loss

    logits = predicted_norm @ target_norm.T / temperature
    positive_mask = (target_norm @ target_norm.T) >= 0.99999
    positive_count = positive_mask.float().sum(dim=1).clamp_min(1.0)

    log_probabilities = F.log_softmax(logits, dim=1)
    forward = -(
        (log_probabilities * positive_mask).sum(dim=1)
        / positive_count
    ).mean()

    log_probabilities = F.log_softmax(logits.T, dim=1)
    backward = -(
        (log_probabilities * positive_mask.T).sum(dim=1)
        / positive_count
    ).mean()
    infonce_loss = 0.5 * (forward + backward)

    if loss_type == "infonce":
        return infonce_loss
    return cosine_loss + infonce_relative_weight * infonce_loss
