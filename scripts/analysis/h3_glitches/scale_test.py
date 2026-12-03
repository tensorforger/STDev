"""
Content scale test: the official H3 decode of a latent is resampled (bicubic, antialiased) by several factors,
re-encoded with the H3 encoder and translated. Writes a contact sheet of the top flat area glitch spots per scale
(H3 decode | translation) and the top scores.
"""

import sys

import numpy as np
import torch
import torch.nn.functional as functional
from common import (
    Path,
    decode,
    encode,
    flat_area_glitch_map,
    load_latent,
    load_translator,
    load_vae,
    translate,
)
from PIL import Image

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY  # noqa: E402

OUTPUT_DIRECTORY = ANALYSIS_OUTPUTS_DIRECTORY / "h3_glitches"
SPOTS = 6
TILE = 96


def resample(image: torch.Tensor, factor: float) -> torch.Tensor:
    """
    args:
        image: [H, W, 3], values: [0...1]
    returns:
        image: [round(H * factor / 16) * 16, ..., 3], values: [0...1]
    """
    height = max(256, round(image.shape[0] * factor / 16) * 16)
    width = max(256, round(image.shape[1] * factor / 16) * 16)
    resized = functional.interpolate(
        image.permute(2, 0, 1)[None], size=(height, width), mode="bicubic", antialias=True, align_corners=False
    )
    return resized[0].permute(1, 2, 0).clamp(0, 1)


def top_spots(score: torch.Tensor) -> list:
    masked = score.clone()
    spots = []
    for _ in range(SPOTS):
        row, column = divmod(int(masked.argmax()), masked.shape[1])
        spots.append((row * 4, column * 4, float(masked[row, column])))
        masked[max(0, row - 12) : row + 13, max(0, column - 12) : column + 13] = -1
    return spots


def main() -> None:
    latent_path = Path(sys.argv[1])
    factors = [float(value) for value in sys.argv[2].split(",")]
    grain = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    generator = torch.Generator().manual_seed(0)
    h3_vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
    flux_vae = load_vae("flux2-vae_small.safetensors")
    translator = load_translator("1step")
    source_image = decode(h3_vae, load_latent(latent_path))
    columns = []
    for factor in factors:
        resampled = resample(source_image, factor)
        if grain > 0:
            resampled = (resampled + grain * torch.randn(resampled.shape, generator=generator)).clamp(0, 1)
        latents = encode(h3_vae, resampled)
        reference = decode(h3_vae, latents)
        translated = decode(flux_vae, translate(translator, latents, seed=4, hff=0.9))
        score = flat_area_glitch_map(reference, translated)
        spots = top_spots(score)
        print(
            f"factor {factor}: size {tuple(reference.shape[:2])} top scores {[round(value, 2) for _, _, value in spots]}"
        )
        tiles = []
        for row, column, _ in spots:
            top = min(max(0, row - TILE // 2), reference.shape[0] - TILE)
            left = min(max(0, column - TILE // 2), reference.shape[1] - TILE)
            pair = [image[top : top + TILE, left : left + TILE] for image in (reference, translated)]
            tiles.append(torch.cat([pair[0], torch.ones(TILE, 2, 3), pair[1], torch.ones(TILE, 8, 3)], dim=1))
            tiles.append(torch.ones(4, tiles[-1].shape[1], 3))
        columns.append(torch.cat(tiles))
    grid = torch.cat(columns, dim=1)
    picture = Image.fromarray((grid.clamp(0, 1).numpy() * 255).astype(np.uint8))
    picture.resize((picture.width * 2, picture.height * 2), Image.NEAREST).save(
        OUTPUT_DIRECTORY / f"scale_{latent_path.stem}_grain{grain}.png"
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
