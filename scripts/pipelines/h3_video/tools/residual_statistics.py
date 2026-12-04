"""
Per channel mean / std of the residual (target - aligned source, H3VideoUpscalerTransformer.to_residual before
normalization) per upscale mode, measured on the pretrain cache. The mode of a shard follows from its shapes
(upscale_mode_index). Prints the RESIDUAL_MEAN_* / RESIDUAL_STD_* tables to paste into
src/stdev/pipelines/h3_video/pretrain/config.py.

Usage: .venv/bin/python scripts/pipelines/h3_video/tools/residual_statistics.py --data-run-name h3_video_data
    [--shards-per-mode 300]
"""

import argparse
import random

import torch

from stdev.data.shard_cache import list_shards, read_shard_tensors
from stdev.pipelines.h3_video.model import (
    LATENT_CHANNELS,
    UPSCALE_MODES,
    align_source,
    upscale_mode_index,
)
from stdev.pipelines.h3_video.pretrain.config import TOKEN_CLASSES
from stdev.training.run_paths import data_run_paths


def format_table(name: str, values: torch.Tensor) -> str:
    numbers = [f"{value:.4f}" for value in values.tolist()]
    return (
        f"{name} = (\n    {', '.join(numbers[:12])},\n    {', '.join(numbers[12:])},\n)  # fmt: skip"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-run-name", required=True)
    parser.add_argument("--shards-per-mode", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = data_run_paths(arguments.data_run_name).cache
    shards = [shard for token_class in TOKEN_CLASSES for shard in list_shards(cache / token_class.name)]
    random.Random(arguments.seed).shuffle(shards)

    # Per mode: token count, sum, sum of squares per channel (float64).
    counts = {mode: 0 for mode in UPSCALE_MODES}
    sums = {mode: torch.zeros(LATENT_CHANNELS, dtype=torch.float64, device=device) for mode in UPSCALE_MODES}
    squares = {mode: torch.zeros(LATENT_CHANNELS, dtype=torch.float64, device=device) for mode in UPSCALE_MODES}
    shards_used = {mode: 0 for mode in UPSCALE_MODES}
    for shard in shards:
        if all(shards_used[mode] >= arguments.shards_per_mode for mode in UPSCALE_MODES):
            break
        try:
            tensors = read_shard_tensors(shard, ("latents_source", "latents_target"))
        except (FileNotFoundError, OSError, KeyError, RuntimeError):
            continue
        latents_source = tensors["latents_source"].to(device)  # [N, C, T_s, h, w]
        latents_target = tensors["latents_target"].to(device)  # [N, C, T_t, H, W]
        mode = UPSCALE_MODES[upscale_mode_index(latents_source.shape[2:], latents_target.shape[2:])]
        if shards_used[mode] >= arguments.shards_per_mode:
            continue
        shards_used[mode] += 1
        residual = latents_target - align_source(latents_source, tuple(latents_target.shape[2:]))
        residual = residual.double().transpose(0, 1).reshape(LATENT_CHANNELS, -1)  # [C, tokens]
        counts[mode] += residual.shape[1]
        sums[mode] += residual.sum(1)
        squares[mode] += residual.square().sum(1)

    print(f"residual statistics: shards per mode {shards_used}, tokens per mode {counts}", flush=True)
    for mode in UPSCALE_MODES:
        if counts[mode] == 0:
            print(f"# {mode}: no shards", flush=True)
            continue
        mean = sums[mode] / counts[mode]
        std = (squares[mode] / counts[mode] - mean.square()).clamp_min(0).sqrt()
        print(format_table(f"RESIDUAL_MEAN_{mode.upper()}", mean), flush=True)
        print(format_table(f"RESIDUAL_STD_{mode.upper()}", std), flush=True)


if __name__ == "__main__":
    main()
