"""Zoomed crops (native H3 decode | translator decode) of the worst colour error tokens of saved ComfyUI image pairs."""

import sys

import numpy as np
import torch
from common import token_color_error
from PIL import Image

CROP_TOKENS = 8
ZOOM = 2


def load(path: str) -> torch.Tensor:
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")) / 255.0).float()


def main() -> None:
    reference_path, translated_path, output_path, count = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    reference, translated = load(reference_path), load(translated_path)
    error = token_color_error(reference, translated)
    masked = error.clone()
    rows = []
    size = CROP_TOKENS * 16
    for _ in range(count):
        row, column = divmod(int(masked.argmax()), masked.shape[1])
        print(row, column, round(float(masked[row, column]), 1))
        masked[max(0, row - 4) : row + 5, max(0, column - 4) : column + 5] = -1
        top = min(max(0, (row - CROP_TOKENS // 2) * 16), reference.shape[0] - size)
        left = min(max(0, (column - CROP_TOKENS // 2) * 16), reference.shape[1] - size)
        pair = [image[top : top + size, left : left + size] for image in (reference, translated)]
        rows.append(torch.cat([pair[0], torch.ones(size, 4, 3), pair[1]], dim=1))
    grid = torch.cat(
        [
            torch.cat([rows[i], torch.ones(rows[i].shape[0], 8, 3), rows[i + 1]], dim=1)
            for i in range(0, len(rows) - 1, 2)
        ],
        dim=0,
    )
    image = Image.fromarray((grid.clamp(0, 1).numpy() * 255).astype(np.uint8))
    image.resize((image.width * ZOOM, image.height * ZOOM), Image.NEAREST).save(output_path)


if __name__ == "__main__":
    main()
