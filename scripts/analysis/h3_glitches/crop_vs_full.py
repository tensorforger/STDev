"""Glitch spot: translation of the whole latent vs a training sized crop around the spot (local vs global cause)."""

import sys

import numpy as np
import torch
from common import (
    Path,
    decode,
    load_latent,
    load_translator,
    load_vae,
    token_color_error,
    translate,
)
from PIL import Image

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

OUTPUT_DIRECTORY = ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches"


def main() -> None:
    latent_path, row, column, crop_size = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    kind = sys.argv[5] if len(sys.argv) > 5 else "1step"
    latents = load_latent(latent_path)
    height, width = latents.shape[-2:]
    top = min(max(0, row - crop_size // 2), height - crop_size)
    left = min(max(0, column - crop_size // 2), width - crop_size)
    h3_vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
    flux_vae = load_vae("flux2-vae_small.safetensors")
    translator = load_translator(kind)
    reference = decode(h3_vae, latents)
    full = decode(flux_vae, translate(translator, latents, seed=4, hff=0.9))
    crop = decode(
        flux_vae, translate(translator, latents[..., top : top + crop_size, left : left + crop_size], seed=4, hff=0.9)
    )
    pixel_box = (slice(top * 16, (top + crop_size) * 16), slice(left * 16, (left + crop_size) * 16))
    full_crop, reference_crop = full[pixel_box], reference[pixel_box]
    local_row, local_column = row - top, column - left
    window = (slice(local_row - 2, local_row + 3), slice(local_column - 2, local_column + 3))
    for name, image in (("full", full_crop), ("crop", crop)):
        error = token_color_error(reference_crop, image)
        print(
            f"{name}: spot max dE {error[window].max():.1f}, crop max dE {error.max():.1f}, median {error.median():.2f}"
        )
    span = (
        slice(max(0, (local_row - 4) * 16), (local_row + 5) * 16),
        slice(max(0, (local_column - 4) * 16), (local_column + 5) * 16),
    )
    tiles = [image[span] for image in (reference_crop, full_crop, crop)]
    grid = torch.cat([torch.cat([tile, torch.ones(tile.shape[0], 4, 3)], dim=1) for tile in tiles], dim=1)
    picture = Image.fromarray((grid.clamp(0, 1).numpy() * 255).astype(np.uint8))
    picture.resize((picture.width * 3, picture.height * 3), Image.NEAREST).save(
        OUTPUT_DIRECTORY / f"crop_vs_full_{latent_path.stem}_{crop_size}_{kind}.png"
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
