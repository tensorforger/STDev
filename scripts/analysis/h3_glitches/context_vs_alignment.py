"""
Separates the two effects of cropping on a glitch spot: global statistics (window aligned crops of several sizes)
and window grid alignment (whole latent shifted by 1-3 H3 tokens). Renders the spot for every variant.
"""

import sys

import numpy as np
import torch
from common import Path, decode, load_latent, load_translator, load_vae, translate
from PIL import Image

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

OUTPUT_DIRECTORY = ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches"
RADIUS = 3


def variants(latents: torch.Tensor, row: int, column: int) -> list:
    """
    returns:
        (name, latents variant, top offset, left offset) with offsets in H3 tokens of the variant origin in the original
    """
    height, width = latents.shape[-2:]
    result = [("full", latents, 0, 0)]
    for shift in (1, 2, 3):
        result.append((f"shift{shift}", latents[..., shift:, shift:], shift, shift))
    for size in (64, 32, 16):
        top = min(max(0, (row - size // 2) // 4 * 4), (height - size) // 4 * 4)
        left = min(max(0, (column - size // 2) // 4 * 4), (width - size) // 4 * 4)
        result.append((f"aligned{size}", latents[..., top : top + size, left : left + size], top, left))
    return result


def main() -> None:
    latent_path, row, column = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    kind = sys.argv[4] if len(sys.argv) > 4 else "1step"
    latents = load_latent(latent_path)
    h3_vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
    flux_vae = load_vae("flux2-vae_small.safetensors")
    translator = load_translator(kind)
    reference = decode(h3_vae, latents)
    window = (
        slice((row - RADIUS) * 16, (row + RADIUS + 1) * 16),
        slice((column - RADIUS) * 16, (column + RADIUS + 1) * 16),
    )
    tiles = [reference[window]]
    names = ["h3"]
    full_tile = None
    for name, variant, top, left in variants(latents, row, column):
        image = decode(flux_vae, translate(translator, variant, seed=4, hff=0.9))
        local = (
            slice((row - top - RADIUS) * 16, (row - top + RADIUS + 1) * 16),
            slice((column - left - RADIUS) * 16, (column - left + RADIUS + 1) * 16),
        )
        tile = image[local]
        if full_tile is None:
            full_tile = tile
        print(
            f"{name:10s} shape {tuple(variant.shape[-2:])} mean abs diff to full at spot {(tile - full_tile).abs().mean():.4f}"
        )
        tiles.append(tile)
        names.append(name)
    grid = torch.cat([torch.cat([tile, torch.ones(tile.shape[0], 3, 3)], dim=1) for tile in tiles], dim=1)
    picture = Image.fromarray((grid.clamp(0, 1).numpy() * 255).astype(np.uint8))
    picture = picture.resize((picture.width * 2, picture.height * 2), Image.NEAREST)
    picture.save(OUTPUT_DIRECTORY / f"cva_{latent_path.stem}_{row}_{column}_{kind}.png")
    print("order:", names)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
