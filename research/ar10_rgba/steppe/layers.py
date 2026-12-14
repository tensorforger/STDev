"""Prepare matched frozen latent pairs for a clean, alpha-aware 128² to 256² Steppe test."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
sys.path.insert(0, str(PHASE))
from cache_ar10_generation import DATASET, reduce_pixels
from interface import TEST, TRAIN

PAIR_BATCH = 32


def reduce_rgba(pixels: torch.Tensor) -> torch.Tensor:
    """Straight [N,4,256,256] byte-valued RGBA scaled to [0,1] to byte-rounded [N,4,128,128]."""
    data = pixels.mul(255).round()
    alpha = data[:, 3:]
    pooled = functional.avg_pool2d(torch.cat((data[:, :3] * alpha, alpha), dim=1), 2) * 4
    coverage = pooled[:, 3:]
    opacity = ((coverage + 2) / 4).floor()
    color = ((pooled[:, :3] + (coverage / 2).floor()) / coverage.clamp(min=1)).floor()
    return torch.cat((torch.where(opacity == 0, 128.0, color), opacity), dim=1) / 255


def cubic(pixels: torch.Tensor) -> torch.Tensor:
    """Return straight [B,4,256,256] floats after bicubic enlargement of associated 128² RGBA."""
    a = pixels[:, 3:]
    values = torch.cat((pixels[:, :3] * a, a), dim=1)
    enlarged = functional.interpolate(values, scale_factor=2, mode="bicubic", align_corners=False)
    alpha = enlarged[:, 3:].clamp(0, 1)
    color = torch.where(alpha > 0, enlarged[:, :3] / alpha.clamp_min(1e-8), 128 / 255)
    return torch.cat((color.clamp(0, 1), alpha), dim=1)


def paired_sources(root: Path, smoke: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Two byte stores plus asset lookup for the exact generation training and validation subjects."""
    layers = TRAIN if root == TRAINING_DATA_DIRECTORY else TEST
    source = root / DATASET
    record = json.loads((source / "manifest.json").read_text())
    assert record["source"] == json.loads((layers / "manifest.json").read_text())["sha256"]
    indices = np.array(record["asset_indices"])
    if smoke:
        labels = np.load(source / "labels.npy")
        take = np.concatenate([np.where(labels == i)[0][:4] for i in np.unique(labels)])
        indices = indices[take]
    target = np.load(layers / "rgba.npy", mmap_mode="c")
    low = np.load(source / "rgba.npy", mmap_mode="c")
    return target, low[:, take] if smoke else low, indices, record


def compute_statistics(high: torch.Tensor, low: torch.Tensor) -> dict:
    """Training HR mean and population SD plus residual SD from [B,C,32,32] / [B,C,16,16] FP16 pairs."""
    sums = high.new_zeros((4, high.size(1)), dtype=torch.float64)
    count = 0
    for target, source in zip(high.split(128), low.split(128), strict=True):
        target = target.float()
        delta = target - functional.interpolate(
            source.float(), scale_factor=2, mode="bilinear", align_corners=False
        )
        for i, values in enumerate([target, target.square(), delta, delta.square()]):
            sums[i] += values.sum((0, 2, 3), dtype=torch.float64)
        count += len(target) * target.size(2) * target.size(3)
    mean, square, offset, residual = sums / count
    spread = (square - mean.square()).clamp_min(0).sqrt()
    scale = (residual - offset.square()).clamp_min(0).sqrt()
    assert sums.isfinite().all() and (spread > 1e-6).all() and (scale > 1e-6).all()
    return dict(
        mean=mean.tolist(),
        std=spread.tolist(),
        residual_mean=offset.tolist(),
        residual_std=scale.tolist(),
    )


@torch.inference_mode()
def prepare(vae: nn.Module, smoke: bool) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Encode frozen posterior means into [N,C,32,32] and [N,C,16,16] FP16 CUDA arrays."""
    begin = time.monotonic()
    target, low, ids, metadata = paired_sources(TRAINING_DATA_DIRECTORY, smoke)
    n = len(ids) * len(low)
    channels = vae.latent_channels
    high = torch.empty((n, channels, 32, 32), device="cuda", dtype=torch.float16)
    small = torch.empty((n, channels, 16, 16), device="cuda", dtype=torch.float16)
    largest = torch.zeros((), device="cuda")
    for view in range(len(low)):
        for start in range(0, len(ids), PAIR_BATCH):
            stop = min(len(ids), start + PAIR_BATCH)
            section = slice(view * len(ids) + start, view * len(ids) + stop)
            images = (
                torch.from_numpy(target[ids[start:stop], view]).cuda().permute(0, 3, 1, 2).float()
                / 255
            )
            reduced = reduce_rgba(images)
            expected = torch.from_numpy(low[view, start:stop]).cuda().permute(0, 3, 1, 2)
            largest = torch.maximum(largest, (reduced.mul(255).round() - expected).abs().max())
            high[section] = vae.encode(images)[:, :, 0]
            small[section] = vae.encode(reduced.contiguous(memory_format=torch.channels_last))[
                :, :, 0
            ]
    assert not largest.item()
    statistics = compute_statistics(high, small)
    statistics.update(
        views=len(low),
        samples=n,
        channels=channels,
        sha256=metadata["sha256"],
        target_sha256=metadata["source"],
        seconds=time.monotonic() - begin,
    )
    print("prepared", n, channels, "in", round(statistics["seconds"], 2), "s", flush=True)
    return high, small, statistics


def test() -> None:
    """Validate associated-color reduction against the integer CPU reference on held-out crops."""
    torch.set_num_threads(5)
    for root in (TRAINING_DATA_DIRECTORY, BENCHMARK_DATA_DIRECTORY):
        target, low, ids, _ = paired_sources(root, True)
        for i in range(len(low)):
            images = target[ids, i]
            expected = reduce_pixels(images)
            tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
            reduced = reduce_rgba(tensor)
            np.testing.assert_array_equal(expected, low[i])
            np.testing.assert_array_equal(
                reduced.mul(255).round().byte().permute(0, 2, 3, 1).numpy(), expected
            )
            result = cubic(reduced)
            assert result.shape == tensor.shape and result.isfinite().all()
        print(root.name, len(ids) * len(low), "pairs exact")
    torch.manual_seed(109)
    x = torch.randn(131, 36, 32, 32).half()
    y = torch.randn(131, 36, 16, 16).half()
    stats = compute_statistics(x, y)
    residual = x.float() - functional.interpolate(
        y.float(), scale_factor=2, mode="bilinear", align_corners=False
    )
    for key, source in (("std", x), ("residual_std", residual)):
        torch.testing.assert_close(
            torch.tensor(stats[key]), source.float().std((0, 2, 3), correction=0)
        )
    print("normalization verified")


if __name__ == "__main__":
    test()
