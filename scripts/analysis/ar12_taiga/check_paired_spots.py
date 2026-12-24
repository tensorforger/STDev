"""Exercise signed color changes, smooth masks and paired region selection without model weights."""

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from paired_spots import maximum
from seed_imprint import design_contrast


def main() -> None:
    mask = np.ones((3, 4), dtype=np.bool_)
    mask[1, 1] = False
    fields = []
    for k in (1, -1):
        color = np.zeros((3, 4, 3), np.float32)
        color[1, 1, 0] = 100
        color[1, 2, 0] = 90 * k
        color[2, 0] = [4 + k, 0, -2]
        strength = np.zeros((3, 4, 1), np.float32)
        strength[0, 3] = 20 * k
        strength[1, 1] = 30
        strength[2, 2] = 4 + k
        fields.append(
            dict(
                high_chroma=color,
                high_mean_chroma=color / 2,
                high_repeat_chroma=color * 2,
                low_texture=strength,
                low_mean_texture=strength * 0.75,
            )
        )
    left, right = fields
    best = maximum(left, right, mask, "high", "chroma")
    assert best == dict(
        value=5.0,
        x=8,
        y=40,
        direction="R−B",
        direct=[7.0, 5.0],
        control=[3.5, 2.5],
        repeat=[14, 10],
    ), best
    assert maximum(left, right, mask, "low", "texture") == dict(
        value=3.0,
        x=40,
        y=40,
        direction="increase",
        direct=[5, 3],
        control=[3.75, 2.25],
    )
    expected = design_contrast(
        {
            (a, b, i, j): float(i == j)
            for a, b in itertools.combinations(range(3), 2)
            for i, j in itertools.product(range(3), repeat=2)
        }
    )
    assert expected == dict(same=1.0, different=0.0, delta=1.0, rank=1, orders=36)
    print("Aligned spot checks passed")


if __name__ == "__main__":
    main()
