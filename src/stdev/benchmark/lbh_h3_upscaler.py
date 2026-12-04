"""
Third-party reference: LBH-123-AI MiniMax-H3 latent upscaler, "2D conv v1" release (Apache-2.0,
https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler, ComfyUI node
https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler @ f34cadb, `nodes/minimax_h3_latent_upscaler_2d.py`).

A 182M 2D conv ResNet run per frame (frames folded into the batch, GroupNorm per frame) with shared non-causal temporal
depthwise convolutions (k = 5) after every second block, bilinear feature upsampling in the middle, Fourier embedding of
the scale and a "sharpness tier" (1 = most faithful). Spatial upscaling only: the frame count is preserved.
This is a reduction of the upstream classes to the configuration of this checkpoint (no CoordConv, SE, large kernel,
post-upsample refine or learned pixel shuffle); attribute names are kept so the state dict loads with strict=True.

Normalization: ComfyUI's H3 `latent["samples"]` are already normalized with the VAE config mean / std, and the node
normalizes them once more before the model (and inverts that after it). So the model works on doubly normalized
latents: `upscale` below applies the extra normalization to latents of `stdev.vaes.minimax_h3_vae.MiniMaxH3VAE` (checked
on vk-50k: latent MSE 0.064 vs 65 without it; bilinear 0.50).
"""

import json


import torch
import torch.nn as nn
import torch.nn.functional as functional
from safetensors.torch import load_file

from stdev.paths import MODELS_DIRECTORY

LBH_WEIGHTS_PATH = (
    MODELS_DIRECTORY
    / "Minimax_h3_latent_Upscaler"
    / "minimax_h3_latent_upscaler_2d_conv_v1"
    / "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
)
TEMPORAL_OVERLAP = 2 * 12


def group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(32 if channels >= 32 else channels, channels)


class FourierScaleEmbedding2D(nn.Module):
    """
    Fourier codes (16 frequencies, phases not multiplied by pi) of scale_h, scale_w and tier - 1, then an MLP.
    """

    def __init__(self, embed_dim: int, num_frequencies: int = 16, tier_dim: int = 32) -> None:
        super().__init__()
        self.num_frequencies = num_frequencies
        self.linear = nn.Sequential(
            nn.Linear(4 * num_frequencies + tier_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, scale_height: float, scale_width: float, tier: int) -> torch.Tensor:
        """
        returns:
            embedding: [1, embed_dim], weight dtype
        """
        device = self.linear[0].weight.device
        frequencies = 2.0 ** torch.arange(self.num_frequencies, device=device).float()
        values = torch.tensor([scale_height, scale_width, float(tier) - 1.0], device=device)  # [3]
        angles = values[:, None] * frequencies[None, :]  # [3, F]
        embedding = torch.cat(
            [angles[0].sin(), angles[0].cos(), angles[1].sin(), angles[1].cos(), angles[2].sin(), angles[2].cos()]
        )[None]
        return self.linear(embedding.to(self.linear[0].weight.dtype))


class TemporalConv(nn.Module):
    """
    Residual non-causal depthwise temporal convolution (kernel 5, zero padding) + pointwise convolution.
    """

    def __init__(self, channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.norm = group_norm(channels)
        self.dwconv = nn.Conv3d(channels, channels, (kernel_size, 1, 1), padding=(kernel_size // 2, 0, 0), groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def forward(self, features: torch.Tensor, batch_size: int) -> torch.Tensor:
        """
        args:
            features: [B * T, C, H, W]
        returns:
            features: [B * T, C, H, W]
        """
        count, channels, height, width = features.shape
        frames = count // batch_size
        hidden = functional.silu(self.norm(features))
        hidden = hidden.reshape(batch_size, frames, channels, height, width).permute(0, 2, 1, 3, 4)
        hidden = self.pwconv(self.dwconv(hidden)).permute(0, 2, 1, 3, 4).reshape(count, channels, height, width)
        return features + hidden


class ResBlockEmb(nn.Module):
    def __init__(self, channels: int, embed_dim: int) -> None:
        super().__init__()
        self.in_layers = nn.Sequential(group_norm(channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 2 * channels))
        self.out_norm = group_norm(channels)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Dropout(p=0.0), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, features: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        hidden = self.in_layers(features)
        scale, shift = self.emb_layers(embedding).to(hidden.dtype)[..., None, None].chunk(2, dim=1)
        hidden = self.out_layers(self.out_norm(hidden) * (1 + scale) + shift)
        return features + hidden


class LatentResizer(nn.Module):
    def __init__(self, channels: int = 640, blocks: int = 12, embed_dim: int = 128, latent_channels: int = 24) -> None:
        super().__init__()
        self.embed = FourierScaleEmbedding2D(embed_dim)
        self.conv_in = nn.Conv2d(latent_channels, channels, 3, padding=1)
        self.in_blocks = nn.ModuleList(ResBlockEmb(channels, embed_dim) for _ in range(blocks))
        self.out_blocks = nn.ModuleList(ResBlockEmb(channels, embed_dim) for _ in range(blocks))
        self.norm_out = group_norm(channels)
        self.conv_out = nn.Conv2d(channels, latent_channels, 3, padding=1)


class LbhH3LatentUpscaler(nn.Module):
    """
    `VideoLatentResizer` of the upstream node: temporal convolution after blocks 0, 2, ..., 10 of each half
    (block 0 shared in the first half, block 1 in the second). Temporal receptive field +-24 latent frames.
    """

    def __init__(self, temporal_every: int = 2) -> None:
        super().__init__()
        self.resizer = LatentResizer()
        channels = self.resizer.conv_in.out_channels
        self.temporal_every = temporal_every
        self.temporal_blocks = nn.ModuleList([TemporalConv(channels), TemporalConv(channels)])

    def forward(self, latents: torch.Tensor, target_size: tuple[int, int], tier: int = 1) -> torch.Tensor:
        """
        args:
            latents: [B, 24, T, H, W], normalized H3 latents
            target_size: (H_out, W_out)
        returns:
            latents: [B, 24, T, H_out, W_out], normalized H3 latents, weight dtype
        """
        batch_size, channels, frames, height, width = latents.shape
        folded = latents.permute(0, 2, 1, 3, 4).reshape(batch_size * frames, channels, height, width)
        embedding = self.resizer.embed(target_size[0] / height, target_size[1] / width, tier)
        features = self.resizer.conv_in(folded.to(embedding.dtype))
        for index, block in enumerate(self.resizer.in_blocks):
            features = block(features, embedding)
            if index % self.temporal_every == 0:
                features = self.temporal_blocks[0](features, batch_size)
        features = functional.interpolate(features, size=target_size, mode="bilinear")
        for index, block in enumerate(self.resizer.out_blocks):
            features = block(features, embedding)
            if index % self.temporal_every == 0:
                features = self.temporal_blocks[1](features, batch_size)
        output = self.resizer.conv_out(functional.silu(self.resizer.norm_out(features)))
        return output.reshape(batch_size, frames, channels, *target_size).permute(0, 2, 1, 3, 4)


class LbhH3Upscaler:
    """
    Reference wrapper: normalized H3 latents in and out (the node's extra normalization inside), tier 1.
    """

    def __init__(self, device: torch.device | str = "cuda", dtype: torch.dtype = torch.float16, tier: int = 1) -> None:
        self.model = load_lbh_h3_upscaler(device, dtype)
        self.dtype = dtype
        self.tier = tier
        config = json.loads((MODELS_DIRECTORY / "MiniMax-H3" / "vae" / "config.json").read_text())
        self.mean = torch.tensor(config["latents_mean"], device=device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(config["latents_std"], device=device).view(1, -1, 1, 1, 1)

    @torch.no_grad()
    def upscale(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, 24, T, H, W], normalized H3 latents (MiniMaxH3VAE)
        returns:
            latents: [B, 24, T, 2H, 2W], normalized H3 latents, dtype: torch.float32
        """
        height, width = latents.shape[-2:]
        doubly_normalized = ((latents.float() - self.mean) / self.std).to(self.dtype)
        output = self.model(doubly_normalized, (2 * height, 2 * width), self.tier).float()
        return output * self.std + self.mean


def load_lbh_h3_upscaler(device: torch.device | str = "cuda", dtype: torch.dtype = torch.float16) -> LbhH3LatentUpscaler:
    model = LbhH3LatentUpscaler()
    model.load_state_dict(load_file(str(LBH_WEIGHTS_PATH)), strict=True)
    return model.to(device, dtype).eval().requires_grad_(False)
