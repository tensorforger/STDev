"""Re-run every intervention from the same initial noise through all four sampler calls."""

import argparse
from contextlib import nullcontext

import numpy as np
import torch
from common import Probe, log, save
from interventions import PHASE_SET, change, components, group_cases

from stdev.benchmark.image_quality import ImageBenchmarkSet
from stdev.benchmark.metrics import roundtrip_errors
from stdev.pipelines.ayvae.pretrain.config import AXIS
from stdev.pipelines.ayvae.pretrain.selection import FOCUS

COLUMNS = (
    "psnr",
    "low_res_mse",
    "chroma_ciede2000",
    "change_rms",
    "gradient_ratio",
    "gradient_error",
    "crop_psnr",
)


def details(pixels: torch.Tensor, indices: list[int]) -> torch.Tensor:
    """Crop [B,3,1024,1024] RGB in [0,1] to [B,3,256,256] at the fixed diagnostic positions."""
    patches = []
    for i, index in enumerate(indices):
        _, x, y = FOCUS[index]
        patches.append(pixels[i, :, y - 128 : y + 128, x - 128 : x + 128])
    return torch.stack(patches)


def gradient_power(pixels: torch.Tensor) -> torch.Tensor:
    """Root mean squared first differences per [B,3,H,W] image in pixel units."""
    return (
        (pixels.diff(dim=2).square().mean((1, 2, 3)) + pixels.diff(dim=3).square().mean((1, 2, 3)))
        / 2
    ).sqrt()


def scores(
    pixels: torch.Tensor,
    baseline: torch.Tensor,
    truth: torch.Tensor,
    low: torch.Tensor,
    indices: list[int],
) -> torch.Tensor:
    """[B,3,1024,1024] predicted, intact and target RGB and [B,3,512,512] input in [0,1] to [B,7] image scores."""

    def psnr(error: torch.Tensor) -> torch.Tensor:
        """PSNR in dB from [B,3,H,W] signed errors in [-1,1]."""
        return -10 * error.double().square().mean((1, 2, 3)).clamp_min(1e-12).log10()

    mse, chroma = roundtrip_errors(pixels, low)
    gap = (pixels - baseline).square().mean((1, 2, 3)).sqrt()
    texture = gradient_power(pixels) / gradient_power(truth).clamp_min(1e-8)
    return torch.stack(
        [
            psnr(pixels - truth),
            mse,
            chroma,
            gap,
            texture,
            gradient_power(pixels - truth),
            psnr(details(pixels - truth, indices)),
        ],
        1,
    )


def cases(probe: Probe, mode: str) -> list[str]:
    intact = ["intact"]
    if mode == "branches":
        return intact + ["B01.A", "B01.F", "B12.A", "B12.F", "B23.F", "B24.A", "B24.F"]
    if mode == "groups":
        return intact + group_cases(probe.output)
    if mode == "intact":
        return intact
    blocks = [n for n in components(probe.predictor.model) if "." not in n]
    if mode == "main":
        return (
            intact
            + blocks
            + [
                "uniform/B23.H*",
                "uniform/B24.H*",
                "uniform/B23.H*+B24.H*",
                "B23.A",
                "B24.A",
                "B03.H16",
                "B03.H17",
                "B03.H16+B03.H17",
                "B08.H14",
                "B24.H11",
                "same/" + PHASE_SET,
                "opposite/" + PHASE_SET,
                "uniform/" + PHASE_SET,
                "restrict/" + PHASE_SET,
            ]
        )
    raise ValueError(mode)


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    dataset = ImageBenchmarkSet(AXIS, (), 1000)
    indices = list(FOCUS)[: arguments.count]
    predictor = probe.predictor
    names = cases(probe, arguments.mode)
    directory = probe.output / (
        "rollout" if arguments.mode == "main" else "rollout_" + arguments.mode
    )
    for start in range(0, len(indices), 2):
        path = directory / f"batch_{start:02d}.npz"
        if path.exists():
            with np.load(path) as prior:
                np.testing.assert_array_equal(prior["names"], names)
            continue
        batch = indices[start : start + 2]
        files = [f"{index:04d}" for index in batch]
        truth = dataset.load_pixels(dataset.ground_truth_directory, files)
        low = dataset.load_pixels(dataset.low_resolution_directory, files)
        results = []
        crops = []
        for name in names:
            probe.yield_device()
            with nullcontext() if name == "intact" else change(predictor.model, name):
                pixels = predictor(torch.tensor(batch)).clamp(0, 1).mul(255).round().div(255)
            if name == "intact":
                baseline = pixels
            results.append(scores(pixels, baseline, truth, low, batch).cpu().numpy())
            patches = details(pixels, batch).permute(0, 2, 3, 1)
            crops.append(patches.mul(255).round().byte().cpu().numpy())
        save(
            path,
            names=np.array(names),
            columns=np.array(COLUMNS),
            indices=np.array(batch),
            results=np.stack(results, 1),
            crops=np.stack(crops, 1),
        )
        log("decoded", start + len(batch), "of", len(indices), len(names), "conditions")
