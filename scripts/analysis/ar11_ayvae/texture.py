"""Diagnostic only, compare the eight saved Axis photographs using AR09 spectra."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_OUTPUTS_DIRECTORY,
)

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from frequency import ratios, statistics

SUITE = "axis_v1_1k_ayvae"


def read_pixels(folder: Path) -> torch.Tensor:
    """Ordered saved PNGs to RGB [8,3,1024,1024] in [0,1] FP32 CPU."""
    images = [
        cv2.cvtColor(cv2.imread(str(folder / f"{index:04d}.png")), cv2.COLOR_BGR2RGB)
        for index in range(8)
    ]
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    target = read_pixels(BENCHMARK_DATA_DIRECTORY / SUITE / "ground_truth")
    paths = [
        BENCHMARK_OUTPUTS_DIRECTORY / SUITE / f"reference_{name}" / "images_None"
        for name in ("oracle", "pixel_bicubic", "flux", "qwen")
    ]
    for run in arguments.runs:
        folder = RESEARCH_OUTPUTS_DIRECTORY / "ar11_ayvae" / f"run_{run}" / "benchmark"
        paths.extend(sorted(folder.glob("images_*")))
    print("Axis 0000..0007 only. Four luma bands, power ratios and correlations")
    for path in paths:
        values = statistics(read_pixels(path), target).numpy()
        results = ratios(values.sum(axis=0))[:4]
        print(path.relative_to(path.parents[2]), results[:, 0].round(3), results[:, 4].round(3))


if __name__ == "__main__":
    main()
