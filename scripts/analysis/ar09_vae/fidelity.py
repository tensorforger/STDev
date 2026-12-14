"""Measure whether a roundtrip's fine texture is phase-aligned with the source."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    research_run_directory,
)

SOURCE = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_flux2_2x" / "ground_truth"
DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "fidelity"
SIZE = 1024
COUNT = 32


def image_folder(name: str) -> Path:
    if name.startswith("late") and name.isalnum():
        return ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "late_phase" / "axis1000" / name / "images"
    if name in {"flux2", "flux2_small", "kvae"}:
        return BENCHMARK_OUTPUTS_DIRECTORY / "vae_roundtrip_axis_v1_1k" / name / "images"
    return research_run_directory("ar09_vae", f"run_{name}") / "benchmark" / "images"


def spectrum(folder: Path) -> torch.Tensor:
    """Read the first 32 RGB PNGs as luma and return [32,1024,1024] complex Fourier amplitudes."""
    window = torch.hann_window(SIZE, periodic=False)
    images = []
    for index in range(COUNT):
        bgr = cv2.imread(str(folder / f"{index:04d}.png"))
        assert bgr.shape == (SIZE, SIZE, 3) and bgr.dtype == np.uint8
        images.append(torch.from_numpy(bgr).float() @ torch.tensor([0.0722, 0.7152, 0.2126]))
    values = torch.stack(images)
    return torch.fft.fft2(values * window[:, None] * window)


def analyze(target: torch.Tensor, output: torch.Tensor) -> list[dict]:
    """Two [N,1024,1024] complex spectra to pooled power ratios and normalized cross-power."""
    frequency = torch.fft.fftfreq(SIZE)
    radius = (frequency.square()[:, None] + frequency.square()).sqrt()
    records = []
    for index in range(4):
        lower = max(index / 8, 1 / 64)
        upper = (index + 1) / 8
        mask = (radius >= lower) & (radius < upper)
        original = target[:, mask]
        reconstructed = output[:, mask]
        original_power = original.abs().square().sum(dtype=torch.float64)
        output_power = reconstructed.abs().square().sum(dtype=torch.float64)
        cross = (original.conj() * reconstructed).real.sum(dtype=torch.float64)
        records.append(
            dict(
                lower=lower,
                upper=upper,
                power=float(output_power / original_power),
                transfer=float(cross / original_power),
                correlation=float(cross / (original_power * output_power).sqrt()),
                relative_error=float((original_power + output_power - 2 * cross) / original_power),
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    DESTINATION.mkdir(parents=True, exist_ok=True)
    target = spectrum(SOURCE)
    print("VAE, power transfer correlation relative-error at 0.25–0.375 and 0.375–0.5 cycles/pixel")
    for name in args.models:
        result = analyze(target, spectrum(image_folder(name)))
        (DESTINATION / f"{name}.json").write_text(json.dumps(result, indent=2))
        print(
            name,
            *(
                round(row[key], 4)
                for row in result[2:]
                for key in ("power", "transfer", "correlation", "relative_error")
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
