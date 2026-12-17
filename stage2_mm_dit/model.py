#!/usr/bin/env python3

import torch
import torch.nn.functional as F
from torch import nn

from .scheduler import SinusoidalTimeEmbedding

MODALITIES = ("eeg", "image", "text")

class MMDiTBlock(nn.Module):
    def __init__(
        self,
        dim,
        heads,
        time_dim,
        mlp_ratio=4.0,
        dropout=0.0,
        shared_blocks=False,
    ):
        super().__init__()
        if dim % heads:
            raise ValueError("token_dim must be divisible by heads")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.shared_blocks = shared_blocks
        self.qkv = nn.ModuleDict()
        self.norm_qkv = nn.ModuleDict()
        self.ada_qkv = nn.ModuleDict()
        self.proj = nn.ModuleDict()
        self.norm_mlp = nn.ModuleDict()
        self.mlp = nn.ModuleDict()
        self.ada_mlp = nn.ModuleDict()
        hidden = int(dim * mlp_ratio)

        for modality in MODALITIES:
            self.norm_qkv[modality] = nn.LayerNorm(
                dim,
                elementwise_affine=False,
            )
            self.qkv[modality] = nn.Linear(dim, 3 * dim)
            self.ada_qkv[modality] = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_dim, 3 * dim),
            )
            self.proj[modality] = nn.Linear(dim, dim)
            self.norm_mlp[modality] = nn.LayerNorm(
                dim,
                elementwise_affine=False,
            )
            self.mlp[modality] = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(approximate="tanh"),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim),
            )
            self.ada_mlp[modality] = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_dim, 3 * dim),
            )

            for layer in (
                self.ada_qkv[modality][-1],
                self.ada_mlp[modality][-1],
            ):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

        if shared_blocks:
            first = MODALITIES[0]
            self.norm_qkv = self.norm_qkv[first]
            self.qkv = self.qkv[first]
            self.ada_qkv = self.ada_qkv[first]
            self.proj = self.proj[first]
            self.norm_mlp = self.norm_mlp[first]
            self.mlp = self.mlp[first]
            self.ada_mlp = self.ada_mlp[first]

        self.dropout = nn.Dropout(dropout)

    def _modulate(self, tensor, shift, scale):
        return tensor * (1 + scale[:, None]) + shift[:, None]

    def _get(self, module, modality):
        if self.shared_blocks:
            return module
        return module[modality]

    def forward(self, tokens, time_embedding, attention_mask):
        batch_size = tokens[0].shape[0]
        queries = []
        keys = []
        values = []
        gates = []

        for index, modality in enumerate(MODALITIES):
            normalized = self._get(self.norm_qkv, modality)(tokens[index])
            shift, scale, gate = self._get(
                self.ada_qkv,
                modality,
            )(time_embedding).chunk(
                3,
                dim=-1,
            )
            modulated = self._modulate(normalized, shift, scale)
            qkv = self._get(self.qkv, modality)(modulated)
            qkv = qkv.reshape(
                batch_size,
                -1,
                3,
                self.heads,
                self.head_dim,
            ).permute(2, 0, 3, 1, 4)
            queries.append(qkv[0])
            keys.append(qkv[1])
            values.append(qkv[2])
            gates.append(gate)

        query = torch.cat(queries, dim=2)
        key = torch.cat(keys, dim=2)
        value = torch.cat(values, dim=2)
        attention = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
        )
        attention = attention.permute(0, 2, 1, 3).reshape(
            batch_size,
            query.shape[2],
            self.dim,
        )

        offset = 0
        outputs = []
        for index, modality in enumerate(MODALITIES):
            length = tokens[index].shape[1]
            modality_attention = attention[:, offset : offset + length]
            offset += length
            projected = self._get(self.proj, modality)(modality_attention)
            tokens[index] = (
                tokens[index] + gates[index][:, None] * self.dropout(projected)
            )
            normalized = self._get(self.norm_mlp, modality)(tokens[index])
            shift, scale, gate = self._get(
                self.ada_mlp,
                modality,
            )(time_embedding).chunk(
                3,
                dim=-1,
            )
            modulated = self._modulate(normalized, shift, scale)
            outputs.append(
                tokens[index]
                + gate[:, None] * self._get(self.mlp, modality)(modulated)
            )
        return outputs

class MMDiTPrior(nn.Module):
    def __init__(
        self,
        embed_dim=1024,
        num_subjects=1,
        eeg_tokens=8,
        image_tokens=8,
        text_tokens=8,
        token_dim=128,
        depth=6,
        heads=4,
        time_embed_dim=256,
        mlp_ratio=4.0,
        dropout=0.1,
        shared_blocks=False,
    ):
        super().__init__()
        token_counts = {
            "eeg": eeg_tokens,
            "image": image_tokens,
            "text": text_tokens,
        }
        self.config = {
            "embed_dim": embed_dim,
            "num_subjects": num_subjects,
            "eeg_tokens": eeg_tokens,
            "image_tokens": image_tokens,
            "text_tokens": text_tokens,
            "token_dim": token_dim,
            "depth": depth,
            "heads": heads,
            "time_embed_dim": time_embed_dim,
            "mlp_ratio": mlp_ratio,
            "dropout": dropout,
            "shared_blocks": shared_blocks,
        }
        self.embed_dim = embed_dim
        self.num_subjects = num_subjects
        self.token_counts = token_counts
        self.token_dim = token_dim

        self.input_projection = nn.ModuleDict(
            {
                modality: nn.Linear(
                    embed_dim,
                    token_counts[modality] * token_dim,
                )
                for modality in MODALITIES
            }
        )
        self.position = nn.ParameterDict(
            {
                modality: nn.Parameter(
                    torch.zeros(1, token_counts[modality], token_dim)
                )
                for modality in MODALITIES
            }
        )
        self.modality_embedding = nn.ParameterDict(
            {
                modality: nn.Parameter(torch.zeros(1, 1, token_dim))
                for modality in MODALITIES
            }
        )
        self.role_embedding = nn.Parameter(torch.zeros(2, 1, token_dim))
        self.subject_embedding = nn.Parameter(
            torch.zeros(num_subjects, 1, token_dim)
        )

        self.time_embedding = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.blocks = nn.ModuleList(
            [
                MMDiTBlock(
                    dim=token_dim,
                    heads=heads,
                    time_dim=time_embed_dim,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    shared_blocks=shared_blocks,
                )
                for _ in range(depth)
            ]
        )
        self.output_norm = nn.ModuleDict(
            {
                modality: nn.LayerNorm(token_dim)
                for modality in MODALITIES
            }
        )
        self.output_projection = nn.ModuleDict(
            {
                modality: nn.Linear(
                    token_counts[modality] * token_dim,
                    embed_dim,
                )
                for modality in MODALITIES
            }
        )

    def forward(
        self,
        inputs,
        present_mask,
        target_mask,
        timesteps,
        subject_ids=None,
    ):
        batch_size = inputs.shape[0]
        if subject_ids is None:
            subject_ids = torch.zeros(
                batch_size,
                dtype=torch.long,
                device=inputs.device,
            )
        else:
            subject_ids = subject_ids.to(
                device=inputs.device,
                dtype=torch.long,
            ).view(batch_size)
        tokens = []
        token_present = []

        for index, modality in enumerate(MODALITIES):
            projected = self.input_projection[modality](
                inputs[:, index]
            ).view(
                batch_size,
                self.token_counts[modality],
                self.token_dim,
            )
            projected = (
                projected
                + self.position[modality]
                + self.modality_embedding[modality]
            )
            role = self.role_embedding[
                target_mask[:, index].long()
            ]
            projected = projected + role
            if modality == "eeg":
                projected = (
                    projected
                    + self.subject_embedding[subject_ids]
                )
            tokens.append(projected)
            token_present.append(
                present_mask[:, index, None].expand(
                    -1,
                    self.token_counts[modality],
                )
            )

        present_tokens = torch.cat(token_present, dim=1)
        attention_mask = torch.zeros(
            batch_size,
            1,
            1,
            present_tokens.shape[1],
            device=inputs.device,
            dtype=inputs.dtype,
        )
        attention_mask.masked_fill_(
            ~present_tokens[:, None, None, :],
            torch.finfo(inputs.dtype).min,
        )

        time_embedding = self.time_mlp(self.time_embedding(timesteps))
        for block in self.blocks:
            tokens = block(tokens, time_embedding, attention_mask)

        outputs = []
        for index, modality in enumerate(MODALITIES):
            normalized = self.output_norm[modality](tokens[index])
            normalized = normalized.reshape(batch_size, -1)
            outputs.append(
                self.output_projection[modality](normalized)
            )
        return torch.stack(outputs, dim=1)

@torch.no_grad()
def generate_mm_embeddings(
    model,
    scheduler,
    condition_features,
    target_indices,
    present_indices,
    num_inference_steps=50,
    guidance_scale=1.0,
    generator=None,
    subject_ids=None,
):
    was_training = model.training
    model.eval()
    device = condition_features.device
    batch_size = condition_features.shape[0]
    num_modalities = len(MODALITIES)

    current = condition_features.clone()
    target_mask = torch.zeros(
        batch_size,
        num_modalities,
        dtype=torch.bool,
        device=device,
    )
    present_mask = torch.zeros_like(target_mask)
    for index in target_indices:
        target_mask[:, index] = True
        present_mask[:, index] = True
        current[:, index] = torch.randn(
            batch_size,
            model.embed_dim,
            generator=generator,
            device=device,
        )
    for index in present_indices:
        present_mask[:, index] = True

    if hasattr(scheduler, "set_timesteps"):
        scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = scheduler.timesteps
    else:
        timesteps = scheduler.timesteps(num_inference_steps, device=device)

    for timestep in timesteps:
        timestep_batch = timestep.expand(batch_size)
        conditional = model(
            current,
            present_mask,
            target_mask,
            timestep_batch,
            subject_ids=subject_ids,
        )
        unconditional_present = target_mask.clone()
        unconditional = model(
            current,
            unconditional_present,
            target_mask,
            timestep_batch,
            subject_ids=subject_ids,
        )
        prediction = unconditional + guidance_scale * (
            conditional - unconditional
        )

        for index in target_indices:
            step_output = scheduler.step(
                prediction[:, index],
                timestep,
                current[:, index],
                generator=generator,
            )
            current[:, index] = (
                step_output.prev_sample
                if hasattr(step_output, "prev_sample")
                else step_output
            )

    if was_training:
        model.train()
    return current
