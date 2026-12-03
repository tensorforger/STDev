"""
Candidate glitch spots for labelling: node-identical translation (1-step, hff 0.9, seed 4) of whole latents, flat area
chroma score against the official H3 decode, numbered contact sheet (H3 decode | translation) of the top spots.

usage: python propose_candidates.py OUTPUT_DIRECTORY SPOTS LATENT_FILE...
"""

import json
import sys

import numpy as np
import torch
from common import (
    Path,
    decode,
    flat_area_glitch_map,
    load_latent,
    load_translator,
    load_vae,
    translate,
)
from PIL import Image, ImageDraw

TILE = 128


def main() -> None:
    output_directory, count = Path(sys.argv[1]), int(sys.argv[2])
    output_directory.mkdir(parents=True, exist_ok=True)
    h3_vae = load_vae("minimax_h3_image_vae_fp16.safetensors")
    flux_vae = load_vae("flux2-vae_small.safetensors")
    translator = load_translator("1step")
    proposals = {}
    for latent_path in map(Path, sys.argv[3:]):
        latents = load_latent(latent_path)
        reference = decode(h3_vae, latents)
        translated = decode(flux_vae, translate(translator, latents, seed=4, hff=0.9))
        score = flat_area_glitch_map(reference, translated)
        masked = score.clone()
        spots = []
        rows = []
        for index in range(count):
            row, column = divmod(int(masked.argmax()), masked.shape[1])
            spots.append(
                {"index": index, "row": row // 4, "column": column // 4, "score": round(float(masked[row, column]), 2)}
            )
            masked[max(0, row - 12) : row + 13, max(0, column - 12) : column + 13] = -1
            top = min(max(0, row * 4 - TILE // 2), reference.shape[0] - TILE)
            left = min(max(0, column * 4 - TILE // 2), reference.shape[1] - TILE)
            pair = [image[top : top + TILE, left : left + TILE] for image in (reference, translated)]
            rows.append(torch.cat([pair[0], torch.ones(TILE, 2, 3), pair[1]], dim=1))
        columns = 4
        while len(rows) % columns:
            rows.append(torch.ones_like(rows[0]))
        grid_rows = [
            torch.cat(
                [torch.cat([rows[r * columns + c], torch.ones(TILE, 8, 3)], dim=1) for c in range(columns)], dim=1
            )
            for r in range(len(rows) // columns)
        ]
        grid = torch.cat([torch.cat([grid_row, torch.ones(8, grid_row.shape[1], 3)]) for grid_row in grid_rows])
        picture = Image.fromarray((grid.clamp(0, 1).numpy() * 255).astype(np.uint8))
        picture = picture.resize((picture.width * 2, picture.height * 2), Image.NEAREST)
        draw = ImageDraw.Draw(picture)
        tile_width = (2 * TILE + 2 + 8) * 2
        for index in range(count):
            draw.text(
                ((index % columns) * tile_width + 4, (index // columns) * (TILE + 8) * 2 + 4),
                str(index),
                fill=(255, 0, 0),
            )
        name = latent_path.stem.removesuffix("_00001_")
        picture.save(output_directory / f"{name}.png")
        proposals[str(latent_path)] = spots
        print(name, [(spot["index"], spot["row"], spot["column"], spot["score"]) for spot in spots], flush=True)
    (output_directory / "proposals.json").write_text(json.dumps(proposals, indent=1))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
