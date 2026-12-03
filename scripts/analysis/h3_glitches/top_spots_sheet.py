"""Contact sheet of the top flat-area glitch spots of translate(generated) against translate(re-encoded)."""

import sys

import numpy as np
import torch
from common import flat_area_glitch_map
from PIL import Image


def top_spots(score: torch.Tensor, count: int) -> list:
    masked = score.clone()
    spots = []
    for _ in range(count):
        row, column = divmod(int(masked.argmax()), masked.shape[1])
        spots.append((row // 4, column // 4, round(float(masked[row, column]), 2)))
        masked[max(0, row - 12) : row + 13, max(0, column - 12) : column + 13] = -1
    return spots


def main() -> None:
    data = torch.load(sys.argv[1])
    output_path, count = sys.argv[2], int(sys.argv[3])
    reference_name = sys.argv[4] if len(sys.argv) > 4 else "translated_reencoded"
    score = flat_area_glitch_map(data[reference_name], data["translated_generated"])
    spots = top_spots(score, count)
    print(spots)
    size = 96
    rows = []
    for row, column, _ in spots:
        top = min(max(0, row * 16 + 8 - size // 2), data["reference"].shape[0] - size)
        left = min(max(0, column * 16 + 8 - size // 2), data["reference"].shape[1] - size)
        tiles = [
            data[name][top : top + size, left : left + size]
            for name in ("reference", "translated_generated", "translated_reencoded")
        ]
        rows.append(torch.cat([torch.cat([tile, torch.ones(size, 3, 3)], dim=1) for tile in tiles], dim=1))
        rows.append(torch.ones(3, rows[-1].shape[1], 3))
    picture = Image.fromarray((torch.cat(rows).clamp(0, 1).numpy() * 255).astype(np.uint8))
    picture.resize((picture.width * 2, picture.height * 2), Image.NEAREST).save(output_path)


if __name__ == "__main__":
    main()
