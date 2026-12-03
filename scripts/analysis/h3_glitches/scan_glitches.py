"""
Translate saved H3 latents, decode with the native H3 decoder and the FLUX.2 small decoder, and report token level
colour error statistics plus crops of the worst tokens (glitch candidates).

usage: python scan_glitches.py OUTPUT_DIRECTORY LATENT_FILE... [--kind 1step|base]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from common import decode, load_latent, load_translator, load_vae, token_color_error, translate
from PIL import Image

CROP_TOKENS = 12


def save_crops(path: Path, reference: torch.Tensor, translated: torch.Tensor, error: torch.Tensor, count: int) -> list:
    worst = []
    masked = error.clone()
    for _ in range(count):
        index = int(masked.argmax())
        row, column = divmod(index, masked.shape[1])
        worst.append((row, column, float(masked[row, column])))
        masked[max(0, row - 6) : row + 7, max(0, column - 6) : column + 7] = -1
    tiles = []
    for row, column, _ in worst:
        top = max(0, (row - CROP_TOKENS // 2) * 16)
        left = max(0, (column - CROP_TOKENS // 2) * 16)
        size = CROP_TOKENS * 16
        pair = [image[top : top + size, left : left + size] for image in (reference, translated)]
        pair = [
            torch.nn.functional.pad(tile, (0, 0, 0, size - tile.shape[1], 0, size - tile.shape[0])) for tile in pair
        ]
        tiles.append(torch.cat(pair, dim=1))
    grid = torch.cat(tiles, dim=0)
    Image.fromarray((grid.clamp(0, 1).numpy() * 255).astype(np.uint8)).save(path)
    return worst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("latent_files", type=Path, nargs="+")
    parser.add_argument("--kind", default="1step")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hff", type=float, default=None)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    h3_vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
    flux_vae = load_vae("flux2-vae_small.safetensors")
    translator = load_translator(arguments.kind)
    results = {}
    for latent_path in arguments.latent_files:
        latents = load_latent(latent_path)
        reference = decode(h3_vae, latents)
        translated = decode(flux_vae, translate(translator, latents, seed=arguments.seed, hff=arguments.hff))
        error = token_color_error(reference, translated)
        name = latent_path.stem.removesuffix("_00001_")
        worst = save_crops(arguments.output_directory / f"{name}_worst.png", reference, translated, error, 4)
        torch.save(error, arguments.output_directory / f"{name}_error.pt")
        statistics = {
            "shape": list(latents.shape[-2:]),
            "max": round(float(error.max()), 2),
            "p99_9": round(float(error.flatten().quantile(0.999)), 2),
            "median": round(float(error.median()), 2),
            "tokens_over_10": int((error > 10).sum()),
            "tokens_over_15": int((error > 15).sum()),
            "worst": [(row, column, round(value, 1)) for row, column, value in worst],
        }
        results[name] = statistics
        print(name, json.dumps(statistics), flush=True)
    (arguments.output_directory / "statistics.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
