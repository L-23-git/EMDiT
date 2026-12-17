
import random
import re

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

def _extract_subject_id(sub: str) -> int:
    match = re.search(r'\d+$', sub)
    return int(match.group()) if match else 0

def _compute_loss(eeg_features, img_features, logit_scale, loss_func,
                  loss_mode: str, alpha: float,
                  text_features=None):
    if loss_mode == 'generation':
        mse = nn.functional.mse_loss(eeg_features, img_features)
        eeg_n = F.normalize(eeg_features, dim=-1)
        img_n = F.normalize(img_features, dim=-1)
        clip_loss = loss_func(eeg_n, img_n, logit_scale)
        return alpha * mse * 10 + (1 - alpha) * clip_loss * 10

    elif loss_mode == 'retrieval':
        eeg_n = F.normalize(eeg_features, dim=-1)
        img_n = F.normalize(img_features, dim=-1)
        img_loss = loss_func(eeg_n, img_n, logit_scale)
        if text_features is not None:
            txt_n = F.normalize(text_features, dim=-1)
            text_loss = loss_func(eeg_n, txt_n, logit_scale)
        else:
            text_loss = img_loss
        return alpha * img_loss + (1 - alpha) * text_loss

    else:
        raise ValueError(f"Unknown loss_mode: {loss_mode!r}. "
                         "Choose 'generation' or 'retrieval'.")

def _logits_for_accuracy(eeg_features, img_pool, logit_scale, loss_mode: str):
    if loss_mode == 'retrieval':
        eeg_n   = F.normalize(eeg_features, dim=-1)
        img_n   = F.normalize(img_pool, dim=-1)
        return logit_scale * eeg_n @ img_n.T
    else:
        return logit_scale * eeg_features @ img_pool.T

def stratified_condition_split(n_classes: int = 1654,
                               conditions_per_class: int = 10,
                               trials_per_condition: int = 4,
                               val_ratio: float = 0.1,
                               seed: int = 42):
    rng = np.random.RandomState(seed)
    total_per_class = conditions_per_class * trials_per_condition

    n_val_conds = max(1, int(round(conditions_per_class * val_ratio)))

    train_indices, val_indices = [], []
    for cls in range(n_classes):
        base = cls * total_per_class
        conds = list(range(conditions_per_class))
        rng.shuffle(conds)
        val_conds = set(conds[:n_val_conds])

        for c in range(conditions_per_class):
            for t in range(trials_per_condition):
                idx = base + c * trials_per_condition + t
                (val_indices if c in val_conds else train_indices).append(idx)

    train_indices.sort()
    val_indices.sort()
    return train_indices, val_indices

def train_encoder_epoch(sub, model, loader, optimizer, device,
                        img_features_all, *,
                        loss_mode: str,
                        alpha: float,
                        text_features_all=None,
                        image_projector=None,
                        image_projector_optimizer=None,
                        image_projector_steps=1):
    model.train()
    img_pool = img_features_all.to(device).float()
    if image_projector is not None:
        image_projector.train()

    subject_id = _extract_subject_id(sub)
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (eeg_data, labels, text, text_feats, img, img_feats) in enumerate(loader):
        eeg_data  = eeg_data.to(device)
        img_feats = img_feats.to(device).float()
        labels    = labels.to(device)
        txt_feats = text_feats.to(device).float()

        if image_projector is not None:
            if image_projector_optimizer is None:
                raise ValueError(
                    "image_projector_optimizer is required when "
                    "image_projector is provided"
                )
            txt_norm = F.normalize(txt_feats, dim=-1)
            for _ in range(max(1, int(image_projector_steps))):
                corrected_image = image_projector(img_feats)
                projector_loss = model.loss_func(
                    F.normalize(corrected_image, dim=-1),
                    txt_norm,
                    model.logit_scale,
                )
                image_projector_optimizer.zero_grad(set_to_none=True)
                projector_loss.backward()
                image_projector_optimizer.step()
            with torch.no_grad():
                img_feats = image_projector(img_feats).detach()
                image_projector.eval()
                target_pool = image_projector(img_pool).detach()
                image_projector.train()
        else:
            target_pool = img_pool

        optimizer.zero_grad()

        batch_size  = eeg_data.size(0)
        subject_ids = torch.full((batch_size,), subject_id,
                                  dtype=torch.long, device=device)
        eeg_features = model(eeg_data, subject_ids).float()

        loss = _compute_loss(
            eeg_features, img_feats, model.logit_scale,
            model.loss_func, loss_mode, alpha,
            text_features=txt_feats)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        with torch.no_grad():
            logits    = _logits_for_accuracy(eeg_features.detach(), target_pool,
                                              model.logit_scale, loss_mode)
            predicted = torch.argmax(logits, dim=1)
            total    += batch_size
            correct  += (predicted == labels).sum().item()

        del eeg_data, eeg_features, img_feats

    return total_loss / (batch_idx + 1), correct / total

@torch.no_grad()
def evaluate_encoder(sub, model, loader, device, img_features_all, *,
                     k: int = 200,
                     loss_mode: str,
                     alpha: float,
                     text_features_all=None,
                     image_projector=None):
    model.eval()
    img_pool = img_features_all.to(device).float()
    if image_projector is not None:
        image_projector.eval()
        with torch.no_grad():
            img_pool = image_projector(img_pool).detach()
    all_classes = set(range(img_pool.size(0)))

    subject_id = _extract_subject_id(sub)
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (eeg_data, labels, text, text_feats, img, img_feats) in enumerate(loader):
        eeg_data  = eeg_data.to(device)
        img_feats = img_feats.to(device).float()
        labels    = labels.to(device)
        txt_feats = text_feats.to(device).float()
        if image_projector is not None:
            with torch.no_grad():
                img_feats = image_projector(img_feats).detach()

        batch_size  = eeg_data.size(0)
        subject_ids = torch.full((batch_size,), subject_id,
                                  dtype=torch.long, device=device)
        eeg_features = model(eeg_data, subject_ids).float()

        loss = _compute_loss(
            eeg_features, img_feats, model.logit_scale,
            model.loss_func, loss_mode, alpha,
            text_features=txt_feats)
        total_loss += loss.item()

        for i, label in enumerate(labels):
            possible  = list(all_classes - {label.item()})
            selected  = random.sample(possible, min(k - 1, len(possible))) + [label.item()]
            sel_feats = img_pool[selected]
            logits    = _logits_for_accuracy(
                eeg_features[i].unsqueeze(0), sel_feats,
                model.logit_scale, loss_mode).squeeze(0)
            pred = selected[torch.argmax(logits).item()]
            if pred == label.item():
                correct += 1
            total += 1

        del eeg_data, eeg_features, img_feats

    return total_loss / (batch_idx + 1), correct / total
