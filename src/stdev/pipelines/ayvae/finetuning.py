"""Shared AyVAE fine-tuning data and velocity objectives."""

import math
import random
from pathlib import Path
from statistics import NormalDist

import torch
from torch.nn.parallel import DistributedDataParallel

from stdev.pipelines.ayvae.cache import Row, read_rows, standardized
from stdev.pipelines.ayvae.pretrain.config import (
    RUN,
    window_directory,
)
from stdev.pipelines.ayvae.pretrain.stream import load_pair
from stdev.training.run_paths import data_run_paths, training_run_paths

GRID = (1.0, 15 / 19, 5 / 9, 5 / 17)
PARENT = training_run_paths(RUN)
WORLD = 8
STEP = 165351


ARMS = ("continuous", "plateau", "endpoint", "grid")


def draw_levels(arm: str, order: random.Random, draws: random.Random) -> list[float]:
    """Use common quantiles and match the two endpoint positions to the fixed grid."""
    grid = order.sample(GRID * 2, WORLD)
    if arm == "grid":
        return grid
    density = 4 / math.sqrt(2 * math.pi)
    levels = []
    for level in grid:
        q = draws.random()
        if arm == "endpoint" and level == 1:
            levels.append(1.0)
            continue
        if arm == "plateau":
            q *= (1 + density) / 2
            if q >= 0.5:
                levels.append(min(0.99999994, 0.5 + (q - 0.5) / density))
                continue
        levels.append(1 / (1 + math.exp(-NormalDist().inv_cdf(max(q, 1e-15)))))
    return levels


def batches(epoch: int) -> list[list[tuple[Path, Row]]]:
    """Shuffle narrow area bands together, avoiding a single large image delaying seven small ones."""
    data = data_run_paths(RUN)
    pairs = []
    for number in (116, 117, 118):
        folder = window_directory(data, number)
        pairs.extend((folder, r) for r in read_rows(folder / "rows.jsonl"))
    assert len(pairs) == len({r.digest for _, r in pairs}) == 10752
    rng = random.Random(89317 + epoch)
    rng.shuffle(pairs)
    pairs.sort(key=lambda item: item[1].tokens)
    blocks = [pairs[j : j + WORLD] for j in range(0, len(pairs), WORLD)]
    rng.shuffle(blocks)
    return blocks


def velocity_loss(
    model: DistributedDataParallel,
    pair: tuple[Path, Row],
    statistics: dict[str, torch.Tensor],
    level: float,
) -> torch.Tensor:
    """FP32 calibration [1,48,1,1] and one RGBA latent pair at sigma in [0,1] to [3] total/RGB/alpha MSE."""
    source, residual, hff = standardized(load_pair(*pair, False), statistics)
    noise = torch.randn_like(residual)
    sigma = torch.full((1,), level, device="cuda")
    noisy = residual.lerp(noise, sigma[:, None, None, None])
    mask = torch.rand(1, device="cuda") >= 0.1
    with torch.autocast("cuda", torch.bfloat16):
        prediction = model(noisy, sigma, source, hff, mask)
    errors = (prediction.float() - (noise - residual)).square()
    return torch.stack(
        [errors.mean(), errors[:, :32].mean().detach(), errors[:, 32:].mean().detach()]
    )
