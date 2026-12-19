"""Normalize source VAEs and present a common 64-channel stride-16 grid."""

import torch
from torch.nn import functional

from stdev.vaes.vae import VAE
from stdev.weights import weight_path


def load_source(ming: bool) -> VAE:
    if ming:
        from stdev.vaes.ming_image_vae import MingImageVAE

        return MingImageVAE(str(weight_path("ming_image_vae").parent), dtype=torch.bfloat16)
    from stdev.vaes.qwen_image_2_1_vae import QwenImage21VAE

    return QwenImage21VAE(str(weight_path("qwen_image_2_1_vae").parent), dtype=torch.bfloat16)


def encode_source(codec: VAE, pixels: torch.Tensor) -> torch.Tensor:
    """Straight RGBA [B,4,H,W] in [0,1] to normalized [B,64,H/16,W/16] codes."""
    codes = codec.encode(pixels)[:, :, 0]
    return functional.pixel_unshuffle(codes, 2) if codes.shape[1] == 16 else codes


def decode_source(codec: VAE, codes: torch.Tensor) -> torch.Tensor:
    """Normalized [B,64,h,w] codes to straight RGBA [B,4,16h,16w] in unit range."""
    if codec.latent_channels == 16:
        codes = functional.pixel_shuffle(codes, 2)
    return codec.decode(codes[:, :, None])
