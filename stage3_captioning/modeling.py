#!/usr/bin/env python3

from __future__ import annotations

from argparse import Namespace
from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn

class SoftPromptProjector(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        prefix_tokens: int,
    ):
        super().__init__()
        if prefix_tokens <= 0:
            raise ValueError("prefix_tokens must be positive")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.prefix_tokens = int(prefix_tokens)
        self.network = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(
                self.hidden_dim,
                self.prefix_tokens * self.output_dim,
            ),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).view(
            features.shape[0],
            self.prefix_tokens,
            self.output_dim,
        )

    def config(self) -> Dict[str, int]:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "prefix_tokens": self.prefix_tokens,
        }

def resolve_dtype(name: str) -> Any:
    if name == "auto":
        return "auto"
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[name]

def resolve_device(name: str, require_cuda: bool = False) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {name}, but CUDA is not available")
    if name == "cuda":
        name = "cuda:0"
    device = torch.device(name)
    if require_cuda and device.type != "cuda":
        raise RuntimeError("This step requires a CUDA device for practical use")
    return device

def clear_rope_cache(model: nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "rope_deltas"):
            module.rope_deltas = None

def load_tokenizer_and_model(args: Namespace) -> Tuple[Any, nn.Module]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad_token nor eos_token")
        tokenizer.pad_token = tokenizer.eos_token

    model_name = args.model.lower()
    model_type = args.model_type
    if model_type == "auto":
        is_qwen_vl = (
            "qwen2.5-vl" in model_name
            or "qwen2_5_vl" in model_name
            or "qwen2-vl" in model_name
            or "qwen2_vl" in model_name
        )
        model_type = "qwen2_5_vl" if is_qwen_vl else "causal"

    model_kwargs = {
        "trust_remote_code": True,
        "local_files_only": args.local_files_only,
        "torch_dtype": resolve_dtype(args.dtype),
    }
    if model_type == "qwen2_5_vl":
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration

            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                args.model,
                **model_kwargs,
            )
        except ImportError:
            try:
                from transformers import AutoModelForImageTextToText

                model = AutoModelForImageTextToText.from_pretrained(
                    args.model,
                    **model_kwargs,
                )
            except ImportError as error:
                raise RuntimeError(
                    "Qwen2.5-VL requires a recent transformers version"
                ) from error
    elif model_type == "causal":
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            **model_kwargs,
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    model.eval()
    model.requires_grad_(False)
    if getattr(args, "gradient_checkpointing", True):
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return tokenizer, model

def build_prompt_ids(tokenizer: Any, prompt: str, device: torch.device) -> torch.Tensor:
    token_ids = tokenizer(
        prompt,
        add_special_tokens=False,
    )["input_ids"]
    if not token_ids:
        raise ValueError("The decoder prompt tokenized to an empty sequence")
    return torch.tensor(token_ids, dtype=torch.long, device=device)

def encode_caption(tokenizer: Any, text: str, max_length: int) -> list[int]:
    if max_length < 2:
        raise ValueError("max_length must be at least 2")
    token_ids = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length - 1,
    )["input_ids"]
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is not None:
        token_ids.append(eos_token_id)
    if not token_ids:
        raise ValueError("A target caption tokenized to an empty sequence")
    return token_ids

def build_training_batch(
    projector: SoftPromptProjector,
    tokenizer: Any,
    model: nn.Module,
    features: torch.Tensor,
    captions: Sequence[str],
    prompt_ids: torch.Tensor,
    device: torch.device,
    max_length: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_rows = [
        encode_caption(tokenizer, caption, max_length) for caption in captions
    ]
    target_width = max(len(row) for row in target_rows)
    pad_id = tokenizer.pad_token_id
    target_ids = torch.full(
        (len(target_rows), target_width),
        pad_id,
        dtype=torch.long,
        device=device,
    )
    target_mask = torch.zeros_like(target_ids, dtype=torch.bool)
    for row_index, row in enumerate(target_rows):
        target_ids[row_index, : len(row)] = torch.tensor(
            row,
            dtype=torch.long,
            device=device,
        )
        target_mask[row_index, : len(row)] = True

    embedding_layer = model.get_input_embeddings()
    if embedding_layer is None:
        raise RuntimeError("The language model has no input embedding layer")
    prompt_tensor = prompt_ids.unsqueeze(0).expand(len(captions), -1)
    prompt_embeddings = embedding_layer(prompt_tensor)
    target_embeddings = embedding_layer(target_ids)
    prefix = projector(features.to(device))
    prefix = prefix.to(dtype=embedding_layer.weight.dtype)

    inputs_embeds = torch.cat(
        [prefix, prompt_embeddings, target_embeddings],
        dim=1,
    )
    labels = torch.full(
        inputs_embeds.shape[:2],
        -100,
        dtype=torch.long,
        device=device,
    )
    target_start = prefix.shape[1] + prompt_tensor.shape[1]
    labels[:, target_start:] = target_ids
    labels[:, target_start:].masked_fill_(~target_mask, -100)
    attention_mask = torch.ones(
        inputs_embeds.shape[:2],
        dtype=torch.long,
        device=device,
    )
    return inputs_embeds, attention_mask, labels

def generate_captions(
    projector: SoftPromptProjector,
    tokenizer: Any,
    model: nn.Module,
    features: torch.Tensor,
    prompt_ids: torch.Tensor,
    device: torch.device,
    max_new_tokens: int,
) -> list[str]:
    embedding_layer = model.get_input_embeddings()
    if embedding_layer is None:
        raise RuntimeError("The language model has no input embedding layer")
    prompt_tensor = prompt_ids.unsqueeze(0).expand(features.shape[0], -1)
    prompt_embeddings = embedding_layer(prompt_tensor)
    prefix = projector(features.to(device))
    prefix = prefix.to(dtype=embedding_layer.weight.dtype)
    inputs_embeds = torch.cat([prefix, prompt_embeddings], dim=1)
    attention_mask = torch.ones(
        inputs_embeds.shape[:2],
        dtype=torch.long,
        device=device,
    )
    clear_rope_cache(model)
    with torch.inference_mode():
        generated = model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

def build_projector(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    prefix_tokens: int,
) -> SoftPromptProjector:
    return SoftPromptProjector(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        prefix_tokens=prefix_tokens,
    )

def load_checkpoint(path: str) -> Dict[str, Any]:
    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a dictionary: {path}")
    if "projector" not in checkpoint:
        raise ValueError(f"Checkpoint has no projector weights: {path}")
    return checkpoint

def projector_from_checkpoint(
    checkpoint: Dict[str, Any],
) -> SoftPromptProjector:
    config = checkpoint.get("projector_config")
    if not isinstance(config, dict):
        config = checkpoint.get("args", {})
    required = ("input_dim", "hidden_dim", "output_dim", "prefix_tokens")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Checkpoint projector config is missing: {missing}")
    projector = build_projector(
        input_dim=int(config["input_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        output_dim=int(config["output_dim"]),
        prefix_tokens=int(config["prefix_tokens"]),
    )
    projector.load_state_dict(checkpoint["projector"], strict=True)
    return projector
