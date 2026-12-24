"""Test the location and join statistics on known residuals before running native samples."""

import json
import math
import sys
from pathlib import Path

import torch

from stdev.paths import EXPORTS_DIRECTORY
from stdev.vaes.taiga import decoder_name

sys.path.insert(0, str(Path(__file__).parent))
from generated_tiles import EFFORTS, PARTIAL, ROOT, SOURCES, TRIALS, digest, path, regions


def check() -> None:
    """Verify the population denominators, distances and thresholds for both orientations."""
    for height, width in ((1040, 784), (784, 1040)):
        delta = torch.zeros(1, 3, height, width)
        baseline = regions(delta, 512)
        assert baseline["peak"] == baseline["all_gradient"] == baseline["join_gradient"] == 0
        assert baseline["adjacent"] == 32 * 784 + 16 * 1040 - 32 * 16
        delta[..., 512:] = 32
        step = regions(delta, 512)
        assert step["over_32"] == 0 and step["over_16"] == height * (width - 512)
        assert step["peak_block_mae"] == 32 and step["distance"] == 0
        assert math.isclose(
            step["join_gradient"],
            32 * height / (((height - 1) // 512) * width + ((width - 1) // 512) * height),
            rel_tol=1e-6,
        )
        assert math.isclose(
            step["all_gradient"], 32 * height / (2 * height * width - height - width), rel_tol=1e-6
        )
        delta[0, 1, 527, 520] = -45
        peak = regions(delta, 512)
        assert peak["distance"] == 8 and peak["over_32"] == 1 and peak["adjacent_over_32"] == 0
        assert peak["x"] == 520 and peak["y"] == 527
        delta[0, 0, 510, 650] = 65
        peak = regions(delta, 512)
        assert peak["distance"] == 1 and peak["over_32"] == 2 and peak["adjacent_over_32"] == 1
        assert peak["x"] == 650 and peak["y"] == 510


def inputs() -> None:
    """Verify generator and decoder hashes against the full-frame tests."""
    for source in SOURCES:
        weights = {e: digest(EXPORTS_DIRECTORY / decoder_name(source, e)) for e in EFFORTS}
        for scene in TRIALS:
            stage = "masked" if scene in PARTIAL else "selected"
            report = json.loads((ROOT / stage / source / scene.name / "review.json").read_bytes())
            settings = report["settings"]
            assert digest(path(source, scene)) == settings["trial"]["sha256"]
            for effort in EFFORTS:
                assert "tile_max" in report["efforts"][effort]
                assert weights[effort] == settings["weights"][effort]["sha256"]


if __name__ == "__main__":
    check()
    inputs()
    print("Residual statistics, 18 native inputs and six packages verified")
