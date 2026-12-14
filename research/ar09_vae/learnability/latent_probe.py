"""Measure class information and local predictability in frozen Imagenette representations."""

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    NUM_TRAIN,
    RESULTS,
    TRAIN,
    VAE_NAMES,
    VALIDATION,
    cache_file,
    labels,
    unpack,
    write_json,
)


def pooled(latents: torch.Tensor) -> torch.Tensor:
    """[N,32,16,16] standardized latents to [N,64] spatial mean and std features."""
    deviation, mean = torch.std_mean(latents, dim=(-2, -1))
    return torch.cat((mean, deviation), dim=1).double()


def ridge(train: torch.Tensor, val: torch.Tensor) -> float:
    """Train and validation features [N,D] in dataset order to held-out classification accuracy."""
    deviation, center = torch.std_mean(train, dim=0)
    design = (train - center) / deviation.clamp_min(1e-8)
    target = functional.one_hot(labels(TRAIN), 10).double()
    intercept = target.mean(0)
    covariance = design.T @ design
    fit = torch.linalg.solve(
        covariance + len(train) * 0.01 * torch.eye(len(covariance), dtype=torch.float64),
        design.T @ (target - intercept),
    )
    scores = ((val - center) / deviation.clamp_min(1e-8)) @ fit + intercept
    return float((scores.argmax(1) == labels(VALIDATION)).double().mean())


def calculate(name: str) -> dict:
    data = torch.load(cache_file(name), weights_only=True, map_location="cpu", mmap=True)
    train = unpack(data["train"][:NUM_TRAIN].float())
    val = ((data["validation"] - data["center"]) / data["deviation"]).bfloat16().float()
    x, y = pooled(train), pooled(val)
    rows = train.movedim(1, -1).reshape(-1, 32)
    eig = torch.linalg.eigvalsh((rows.T @ rows).double() / len(rows)).clamp_min(1e-8)
    weights = eig / eig.sum()
    variance = float(train.square().mean())
    lateral = float((train[:, :, :, 1:] * train[:, :, :, :-1]).mean())
    vertical = float((train[:, :, 1:] * train[:, :, :-1]).mean())
    return dict(
        class_mean=ridge(x[:, :32], y[:, :32]),
        class_mean_std=ridge(x, y),
        rank=float((-(weights * weights.log()).sum()).exp()),
        leading=float(weights[-1]),
        adjacent=(lateral + vertical) / (2 * variance),
        spatial_mean_energy=float(x[:, :32].square().mean()) / variance,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=VAE_NAMES)
    for name in parser.parse_args().models:
        record = calculate(name)
        print(name, record, flush=True)
        write_json(RESULTS / name / "latent_probe.json", record)


if __name__ == "__main__":
    main()
