"""Measure the actual DiT inputs, distinguishing scaling from Gaussianity and independence."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from stdev.paths import MODELS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, VAE_NAMES, cache_file, unpack, write_json

LIMIT = 8
BINS_PER_UNIT = 40


def describe(center: torch.Tensor, scale: torch.Tensor) -> dict:
    """Means and standard deviations [C] of equally sized groups to pooled summaries."""
    return dict(
        mean=float(center.mean()),
        std=float((scale.square().mean() + center.var(unbiased=False)).sqrt()),
        means=[float(center.min()), float(center.max())],
        stds=[float(scale.min()), float(scale.max())],
    )


def before_wrapper(data: dict) -> dict:
    """Estimate raw pre-normalization FLUX.2 moments from BF16 cached standardized tokens."""
    root = MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae"
    with safe_open(
        str(root / "diffusion_pytorch_model.safetensors"), framework="pt", device="cpu"
    ) as file:
        mu = file.get_tensor("bn.running_mean").float()
        scale = (
            file.get_tensor("bn.running_var").float()
            + json.loads((root / "config.json").read_text())["batch_norm_eps"]
        ).sqrt()
    gain = data["deviation"].flatten().repeat_interleave(4) * scale
    offset = data["center"].flatten().repeat_interleave(4) * scale + mu
    first = torch.zeros((128,), dtype=torch.float64)
    second = first.clone()
    for block in data["train"].split(512):
        values = block.flatten(0, 1).float() * gain + offset
        first += values.sum(0, dtype=torch.float64)
        second += values.square().sum(0, dtype=torch.float64)
    length = len(data["train"]) * 256
    mean = first.view(32, 4).sum(1) / length
    deviation = (second.view(32, 4).sum(1) / length - mean.square()).sqrt()
    return describe(mean, deviation)


def measure(name: str) -> dict:
    data = torch.load(cache_file(name), map_location="cpu", weights_only=True, mmap=True)
    stats = dict(
        wrapper=describe(data["center"].flatten().double(), data["deviation"].flatten().double())
    )
    if name == "flux2":
        stats["raw"] = before_wrapper(data)
    elif name == "kvae":
        from stdev.vaes.kvae_image_3_0_vae import LATENTS_MEAN, LATENTS_STD

        scale = torch.tensor(LATENTS_STD, dtype=torch.float64)
        center = torch.tensor(LATENTS_MEAN, dtype=torch.float64)
        stats["raw"] = describe(
            data["center"].flatten().double() * scale + center,
            data["deviation"].flatten().double() * scale,
        )
    else:
        stats["raw"] = stats["wrapper"]
    num_bins = LIMIT * BINS_PER_UNIT
    hist = torch.zeros((32, num_bins + 1), dtype=torch.int64)
    sums = torch.zeros(6, 32, dtype=torch.float64)
    cross = torch.zeros(32, 32, dtype=torch.float64)
    side = torch.zeros(32, dtype=torch.float64)
    count = len(data["train"]) * 256
    for block in data["train"].split(512):
        maps = unpack(block.float())
        side += (maps[:, :, :-1] * maps[:, :, 1:]).sum((0, 2, 3), dtype=torch.float64)
        side += (maps[:, :, :, :-1] * maps[:, :, :, 1:]).sum((0, 2, 3), dtype=torch.float64)
        rows = maps.movedim(1, -1).reshape(-1, 32).contiguous()
        cross += (rows.T @ rows).double()
        cols = rows.T.contiguous()
        power = cols.square()
        absolute = cols.abs()
        for index, values in enumerate(
            (cols, power, power * cols, power.square(), absolute > 3, absolute > 5)
        ):
            sums[index] += values.sum(dim=1, dtype=torch.float64)
        bins = (absolute * BINS_PER_UNIT).clamp_max_(num_bins).long()
        hist.scatter_add_(1, bins, torch.ones_like(bins))
    mu, m2, m3, m4, p3, p5 = sums / count
    variance = m2 - mu.square()
    std = variance.sqrt()
    skew = (m3 - 3 * mu * m2 + 2 * mu.pow(3)) / std.pow(3)
    excess = (m4 - 4 * mu * m3 + 6 * mu.square() * m2 - 3 * mu.pow(4)) / variance.square() - 3
    covariance = cross / count - mu[:, None] * mu
    corr = covariance / (std[:, None] * std)
    offdiag = corr[~torch.eye(32, dtype=torch.bool)]
    stats.update(
        standardized=describe(mu, std),
        abs_skew_median=float(skew.abs().quantile(0.5)),
        excess_median=float(excess.quantile(0.5)),
        excess_range=[float(excess.min()), float(excess.max())],
        tail3=float(p3.mean()),
        tail5=float(p5.mean()),
        above_gauss3=int((p3 > math.erfc(3 / 2**0.5)).sum()),
        cross_abs_mean=float(offdiag.abs().mean()),
        cross_abs_max=float(offdiag.abs().max()),
        adjacent=float((side / (len(data["train"]) * 2 * 15 * 16)).mean()),
    )
    print(name, stats, flush=True)
    assert (hist.sum(1) == count).all()
    stats.update(
        per_channel=dict(
            skew=skew.tolist(), excess=excess.tolist(), tail3=p3.tolist(), tail5=p5.tolist()
        ),
        absolute_counts=hist.tolist(),
    )
    write_json(RESULTS / name / "distribution.json", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=VAE_NAMES)
    for name in parser.parse_args().models:
        measure(name)


if __name__ == "__main__":
    main()
