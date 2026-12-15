"""Fit teacher-specific output projections from full 1024² training inputs.

Collect all solver trajectories with the original CUDA sampler on full frames.
Only the regression is subsampled, using a 32×32 latent region per photo.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from fit_readout import COUNT, PHASE, SEED, TRAIN, full_directory, project, regress, score

ROOT = RESEARCH_DIRECTORY / PHASE
sys.path.insert(0, str(ROOT))
from interface import Pairs, Sampler
from readout_probe import Readout

BATCH = 4
SIDE = 32


def gather(values: torch.Tensor, starts: np.ndarray) -> torch.Tensor:
    """Full [B,C,128,128] features and [B,2] positions to [B,C,SIDE,SIDE] on CPU."""
    return torch.stack(
        [x[:, y : y + SIDE, z : z + SIDE] for x, (y, z) in zip(values, starts, strict=True)]
    ).cpu()


def velocity(engine: Sampler, current: torch.Tensor, sigma: float) -> torch.Tensor:
    """Replay the cached source and base at [B,32,128,128] FP32 residual and scalar time, returning FP32 velocity of the same shape."""
    engine.samples.copy_(current)
    engine.sigmas.fill_(sigma)
    engine.graph.replay()
    return engine.output.to(dtype=torch.float32, copy=True)


@torch.no_grad()
def calibrate(parent: str, grid: list[float], checkpoint: str = "model") -> None:
    if len(parent) != 4 or not parent.isdecimal():
        raise ValueError(parent)
    start = time.monotonic()
    run = load_run(ROOT / "runs" / f"run_{parent}.py")
    if run.steps != 30 or run.shift != 2.0:
        raise ValueError("Expected the original 30-step flow sampler")
    folder = full_directory(parent, run.source, checkpoint)
    file = run.directory() / "checkpoints" / f"{checkpoint}.safetensors"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    folder.mkdir(exist_ok=True, parents=True)
    data = Pairs(run.source, SEED)
    indices = data.random.choice(20000, COUNT, replace=False).repeat(2)
    starts = data.random.integers(0, (128 - SIDE) // 16 + 1, size=(COUNT, 2)).repeat(2, axis=0) * 16
    settings = dict(weights=checkpoint, steps=30, shift=2.0, temperature=1.0, seed=SEED + 1)
    engine = run.sampler(run.efforts[0], settings, False)
    inputs = data.read(run.source, indices[:BATCH])
    engine(inputs, 1)
    torch.cuda.synchronize()
    warmup = time.monotonic() - start
    reference = []
    batches = {sigma: [] for sigma in [0.0] + grid}
    verification_inputs = {}
    for offset in range(0, len(indices), BATCH):
        settings["seed"] = SEED + 1 + offset
        window = slice(offset, offset + BATCH)
        inputs = data.read(run.source, indices[window])
        raw = engine(inputs, 30)
        _, base = engine.coordinates.prepare(inputs)
        clean = engine.coordinates.residual(raw, base)
        reference.append(gather(clean, starts[window]))
        generator = torch.Generator(device=base.device).manual_seed(settings["seed"])
        noise = torch.randn(base.shape, generator=generator, device=base.device)
        first = velocity(engine, noise, 1.0)
        initial = [gather(x, starts[window]) for x in (noise, first)]
        batches[0.0].append(torch.cat(initial, dim=1))
        if window.stop == len(indices):
            verification_inputs[0.0] = torch.cat((noise, first), dim=1)
        for sigma in grid:
            second = velocity(engine, noise + (sigma - 1.0) * first, sigma)
            batches[sigma].append(torch.cat(initial + [gather(second, starts[window])], dim=1))
            if window.stop == len(indices):
                verification_inputs[sigma] = torch.cat((noise, first, second), dim=1)
    torch.cuda.synchronize()
    generation = time.monotonic() - start - warmup
    training_rows = 2 * TRAIN
    target = torch.cat(reference)
    results = []
    for sigma, values in batches.items():
        design = torch.cat(values)
        for method in ("scalar", "diagonal", "dense", "spatial"):
            timestamp = time.monotonic()
            weight, bias = regress(design[:training_rows], target[:training_rows], method)
            output = project(design, weight, bias)
            label = f"{method}_{sigma:g}"
            record = dict(
                directory=folder.name,
                label=label,
                teacher=digest,
                parent=parent,
                checkpoint=checkpoint,
                source=run.source,
                sigma=sigma,
                calls=2 if sigma else 1,
                method=method,
                parameters=weight.numel() + bias.numel(),
                train=score(output[:training_rows], target[:training_rows]),
                validation=score(output[training_rows:], target[training_rows:]),
                readout_seconds=time.monotonic() - timestamp,
            )
            results.append(record)
            save_file(dict(weight=weight, bias=bias), folder / f"{label}.safetensors")
            (folder / f"{label}.json").write_text(json.dumps(record, indent=2))
    selected = {}
    for calls in (1, 2):
        eligible = [record for record in results if record["calls"] == calls]
        best = min(eligible, key=lambda item: item["validation"]["mse"])
        selected[str(calls)] = best["label"]
        print("selected", best["label"], best["validation"], flush=True)
        adapter = Readout(engine, best)
        actual = adapter(inputs, calls)
        features = verification_inputs[best["sigma"]]
        torch.testing.assert_close(
            gather(features, starts[window]), batches[best["sigma"]][-1], atol=0, rtol=0
        )
        expected = engine.coordinates.restore(project(features, adapter.weight, adapter.bias), base)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    elapsed = time.monotonic() - start
    summary = dict(
        full_images=COUNT,
        draws=2,
        regression_side=SIDE,
        training_images=TRAIN,
        seed=SEED,
        parent=parent,
        checkpoint=checkpoint,
        source=run.source,
        indices=indices.tolist(),
        starts=starts.tolist(),
        selected=selected,
        warmup_seconds=warmup,
        trajectory_seconds=generation,
        total_seconds=elapsed,
        image_evaluations=len(indices) * (31 + len(grid)),
        verification_evaluations=BATCH * 3,
        records=results,
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(folder.name, "seconds", elapsed, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent")
    parser.add_argument(
        "--checkpoint", default="model", choices=("model", "minute_05", "minute_15")
    )
    parser.add_argument("--grid", nargs="+", type=float, default=[0.4, 0.5, 0.6, 0.7, 0.8])
    args = parser.parse_args()
    if any(not 0 < x < 1 for x in args.grid) or len(set(args.grid)) != len(args.grid):
        raise ValueError(args.grid)
    calibrate(args.parent, args.grid, args.checkpoint)


if __name__ == "__main__":
    main()
