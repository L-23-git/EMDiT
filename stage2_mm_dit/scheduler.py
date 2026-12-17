
import math

import torch
from torch import nn

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps):
        half = self.dim // 2
        scale = math.log(10000) / max(half - 1, 1)
        frequencies = torch.exp(
            torch.arange(
                half,
                device=timesteps.device,
                dtype=torch.float32,
            )
            * -scale
        )
        angles = timesteps.float()[:, None] * frequencies[None]
        embedding = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=-1,
        )
        if self.dim % 2:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return embedding

class DDPMSchedulerLite:

    def __init__(
        self,
        num_train_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.betas = torch.linspace(
            beta_start,
            beta_end,
            num_train_timesteps,
        )
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.ones(1), self.alphas_cumprod[:-1]],
            dim=0,
        )
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(
            1.0 - self.alphas_cumprod
        )

    def to(self, device):
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.alphas_cumprod_prev = self.alphas_cumprod_prev.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = (
            self.sqrt_one_minus_alphas_cumprod.to(device)
        )
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)

    def add_noise(self, original, noise, timesteps):
        sqrt_alpha = self.sqrt_alphas_cumprod[timesteps][:, None]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[
            timesteps
        ][:, None]
        return sqrt_alpha * original + sqrt_one_minus * noise

    def timesteps(self, num_inference_steps, device):
        return torch.linspace(
            self.num_train_timesteps - 1,
            0,
            num_inference_steps,
            dtype=torch.long,
            device=device,
        )

    def step(
        self,
        noise_prediction,
        timestep,
        sample,
        generator=None,
    ):
        timestep = int(timestep)
        alpha_cumprod = self.alphas_cumprod[timestep]
        alpha_cumprod_prev = self.alphas_cumprod_prev[timestep]
        beta_cumprod = 1.0 - alpha_cumprod
        beta_cumprod_prev = 1.0 - alpha_cumprod_prev
        current_alpha = alpha_cumprod / alpha_cumprod_prev
        current_beta = 1.0 - current_alpha

        predicted_original = (
            sample - torch.sqrt(beta_cumprod) * noise_prediction
        ) / torch.sqrt(alpha_cumprod)
        predicted_original = predicted_original.clamp(-1.0, 1.0)

        original_coefficient = (
            torch.sqrt(alpha_cumprod_prev) * current_beta
        ) / beta_cumprod
        current_coefficient = (
            torch.sqrt(current_alpha) * beta_cumprod_prev
        ) / beta_cumprod
        mean = (
            original_coefficient * predicted_original
            + current_coefficient * sample
        )
        if timestep == 0:
            return mean

        variance = (
            current_beta
            * (1.0 - alpha_cumprod_prev)
            / (1.0 - alpha_cumprod)
        )
        noise = torch.randn(
            sample.shape,
            generator=generator,
            device=sample.device,
            dtype=sample.dtype,
        )
        return mean + torch.sqrt(variance) * noise
