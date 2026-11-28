"""Side by side zoom of saved decodes (a torch dict of [H, W, 3] images) around an H3 token."""

import sys

import numpy as np
import torch
from PIL import Image


def main() -> None:
    data = torch.load(sys.argv[1])
    row, column, output_path = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    names = sys.argv[5].split(",")
    radius = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    tiles = []
    for name in names:
        image = data[name]
        top, left = max(0, (row - radius) * 16), max(0, (column - radius) * 16)
        tile = image[top : (row + radius + 1) * 16, left : (column + radius + 1) * 16]
        tiles.append(torch.cat([tile, torch.ones(tile.shape[0], 4, 3)], dim=1))
    grid = torch.cat(tiles, dim=1)
    picture = Image.fromarray((grid.clamp(0, 1).numpy() * 255).astype(np.uint8))
    zoom = max(1, 1300 // picture.width)
    picture.resize((picture.width * zoom, picture.height * zoom), Image.NEAREST).save(output_path)


if __name__ == "__main__":
    main()
