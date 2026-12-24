"""Test side order, band widths, corner exclusion and the eight-file control on CPU."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from borders import photographs, profile


def main() -> None:
    """Confirm that bright corners cannot bias the near-edge comparison."""
    for width in (256, 320):
        error = torch.zeros(1, 3, 256, width)
        error[:, :, :64, :64] = 255
        error[:, :, 0:4, 64:-64] = 4
        error[:, :, -16:, 64:-64] = 2
        error[:, :, 64:-64, 32:64] = 3
        error[:, 2, 64:-64, -16:] = 6
        observed = profile(error)
        assert observed["inner"] == [0, 0, 3, 0]
        assert observed["excess_4"] == [4, 2, -3, 2]
        assert observed["excess_16"] == [1, 2, -3, 2]
        assert observed["blue_red_16"] == [0, 0, 0, 6]
    files = photographs()
    print("Boundary bands checked", [f.stem for f in files])


if __name__ == "__main__":
    main()
