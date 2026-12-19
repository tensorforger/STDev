"""Image-only sources for the compact RGB translator."""

from importlib import import_module
from pathlib import Path

import torch
from torch.nn import functional

from stdev.paths import PAIR_CACHE_DIRECTORY
from stdev.vaes.vae import VAE
from stdev.weights import weight_path

SOURCES = {
    "wan21": ("wan2_1_vae", "wan_2_1_vae", "Wan21VAE", 64),
    "h3image": ("h3_vae", "minimax_h3_image_vae", "MiniMaxH3ImageVAE", 24),
    "sdxl": ("sdxl_vae", "sdxl_vae", "SDXLVAE", 16),
    "flux1": ("flux1_vae", "flux_1_vae", "Flux1VAE", 64),
    "sd15": ("sd15_vae", "sdxl_vae", "SDXLVAE", 16),
    "sd35": ("sd3_5_vae", "sd_3_5_vae", "SD35VAE", 64),
    "kvae30": ("kvae_2d_3_0", "kvae_image_3_0_vae", "KVAEImage30VAE", 128),
    "dinac3": ("dinac3_96", "dinac3_vae", "Dinac3VAE", 96),
}
SHORT = {"sd15", "sd35", "kvae30", "dinac3"}


def pair_root(source: str) -> Path:
    return PAIR_CACHE_DIRECTORY / f"ayvae_{source}_v1"


def load_rgb(source: str) -> VAE:
    key, module, name, width = SOURCES[source]
    options = {"as_image": True} if source == "wan21" else {}
    codec = getattr(import_module(f"stdev.vaes.{module}"), name)(
        str(weight_path(key).parent), dtype=torch.bfloat16, **options
    )
    assert codec.spatial_compression in (8, 16) and not codec.is_video
    assert codec.latent_channels * (16 // codec.spatial_compression) ** 2 == width
    return codec


def encode_rgb(codec: VAE, pixels: torch.Tensor) -> torch.Tensor:
    """Unit RGB [B,3,H,W] to normalized packed codes [B,C,H/16,W/16]."""
    codes = codec.encode(pixels)[:, :, 0]
    return functional.pixel_unshuffle(codes, 2) if codec.spatial_compression == 8 else codes


def decode_rgb(codec: VAE, codes: torch.Tensor) -> torch.Tensor:
    """Normalized packed codes [B,C,h,w] to unit RGB [B,3,16h,16w] before clipping."""
    if codec.spatial_compression == 8:
        codes = functional.pixel_shuffle(codes, 2)
    return codec.decode(codes[:, :, None])
