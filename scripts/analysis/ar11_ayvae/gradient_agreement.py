"""Measure whether gradients from the three one-step paths agree on parameters they actually share."""

import argparse
import json
import sys
import time
from itertools import combinations
from types import ModuleType

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY

PHASE = "ar11_ayvae"
ROOT = RESEARCH_DIRECTORY / PHASE / "runs"
DATA = TRAINING_DATA_DIRECTORY / "ayvae_4klsdb_20k"
SEED = 711
GROUPS = ("source", "input", "modulation", "attention", "feed_forward", "output")


def category(name: str) -> str:
    if name.startswith("source_encoder."):
        return "source"
    if name.startswith("input_conv."):
        return "input"
    if "modulation" in name or name.startswith("conditioning."):
        return "modulation"
    if name.startswith("blocks."):
        return "feed_forward" if ".feed_forward" in name else "attention"
    if not name.startswith("output."):
        raise ValueError(name)
    return "output"


@torch.no_grad()
def target(
    teacher: nn.Module, source: torch.Tensor, base: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    """Normalized [1,32,64,64] source and [1,32,128,128] base and unit noise to FP32 velocity of that size."""
    grid = torch.linspace(1, 0, 5)
    times = 1.25 * grid / (1 + 0.25 * grid)
    current = noise.clone()
    features = teacher.source_encoder(source)
    previous = last_delta = None
    for sigma, delta in zip(times[:-1], times.diff(), strict=True):
        velocity = teacher.velocity(current, sigma[None], features, base)
        estimate = velocity
        if previous is not None:
            estimate = velocity + 0.55 * delta / last_delta * (velocity - previous)
        current.add_(delta * estimate)
        previous, last_delta = velocity, delta
    return noise - current


def statistics(module: ModuleType, large: nn.Module, small: nn.Module, weight_ratio: float) -> dict:
    """Compare gradients of the two objectives in shared coordinates, before clipping and AdamW."""
    by_name = dict(large.named_parameters())
    sums = {name: np.zeros(3) for name in GROUPS}
    for name, parameter in small.named_parameters():
        if not module.shared(name):
            continue
        left = module.project(name, by_name[name].grad, parameter.shape).flatten()
        right = parameter.grad.flatten()
        sums[category(name)] += [
            torch.dot(left, left).item(),
            torch.dot(right, right).item(),
            torch.dot(left, right).item(),
        ]
    sums["shared"] = sum(sums.values())
    result = {}
    for key, (x, y, z) in sums.items():
        if x and y:
            result[key] = dict(
                cosine=z / np.sqrt(x * y),
                weighted_norm_ratio=weight_ratio * np.sqrt(y / x),
                smaller_to_larger=weight_ratio * z / x,
                larger_to_smaller=z / (weight_ratio * y),
            )
    return result


def measure(run_id: str, checkpoint: str, count: int) -> dict:
    start = time.monotonic()
    run = load_run(ROOT / f"run_{run_id}.py")
    module = sys.modules[run.get_name()]
    if module.SHARING not in ("private", "shared") or run.steps != 1:
        raise ValueError(run_id)
    state = load_file(run.directory() / "checkpoints" / f"{checkpoint}.safetensors")
    networks = {level: module.extract(level, state).eval() for level in run.efforts}
    parent = load_run(ROOT / "run_0000.py")
    teacher = module.network_at(100).eval().requires_grad_(False)
    teacher.load_state_dict(load_file(parent.directory() / "checkpoints/model.safetensors"))
    stats = load_file(DATA / "low.safetensors")
    indices = np.random.default_rng(SEED).choice(20000, count, replace=False)
    random = torch.Generator().manual_seed(SEED)
    values = []
    for index in indices:
        array = np.load(DATA / f"low_{index // 629:03d}.npy", mmap_mode="r")
        raw = torch.from_numpy(array[index % 629].copy()).float()[None]
        source = (raw - stats["center"]) / stats["scale"]
        base = functional.interpolate(source, scale_factor=2, mode="bilinear", align_corners=False)
        noise = torch.randn(base.shape, generator=random)
        velocity = target(teacher, source, base, noise)
        errors = {}
        for level, network in networks.items():
            network.zero_grad(set_to_none=True)
            loss = functional.mse_loss(network(source, base, noise), velocity)
            loss.backward()
            errors[level] = loss.item()
        pairs = {}
        for a, b in combinations(run.efforts, 2):
            ratio = module.LOSS_WEIGHTS[b] / module.LOSS_WEIGHTS[a]
            pairs[f"{a}_{b}"] = statistics(module, networks[a], networks[b], ratio)
        values.append(dict(index=int(index), errors=errors, pairs=pairs))
    summary = {}
    for pair, groups in values[0]["pairs"].items():
        summary[pair] = {}
        for name, template in groups.items():
            rows = [item["pairs"][pair][name] for item in values]
            result = {key: float(np.median([r[key] for r in rows])) for key in template}
            result["negative"] = int(sum(row["cosine"] < 0 for row in rows))
            summary[pair][name] = result
    return dict(
        run_id=run_id,
        checkpoint=checkpoint,
        seed=SEED,
        count=count,
        seconds=time.monotonic() - start,
        medians=summary,
        observations=values,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("0032", "0033"))
    parser.add_argument(
        "--checkpoint", choices=("minute_05", "minute_15", "model"), default="model"
    )
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    result = measure(args.run, args.checkpoint, args.count)
    folder = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "gradient_agreement"
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / f"{args.run}_{args.checkpoint}_{args.count}.json"
    file.write_text(json.dumps(result, indent=2, allow_nan=False))
    for key, groups in result["medians"].items():
        print(key, {k: (round(r["cosine"], 3), r["negative"]) for k, r in groups.items()})
    print(file.name, round(result["seconds"], 2), "s")


if __name__ == "__main__":
    main()
