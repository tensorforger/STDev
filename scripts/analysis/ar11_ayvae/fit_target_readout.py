"""Fit a deterministic translator output to aligned 4KLSDB targets with a frozen flow network."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from stdev.benchmark.run_files import load_run

sys.path.insert(0, str(Path(__file__).parent))
from fit_full_readout import (
    BATCH,
    ROOT,
    SIDE,
    Pairs,
    Readout,
    gather,
    project,
    regress,
    velocity,
)
from fit_readout import DESTINATION

COUNT = 128
TRAIN = 96
SEED = 714
GRID = (0.4, 0.5, 0.6, 0.7, 0.8)


def folder_for(parent: str, source: str, checkpoint: str) -> Path:
    if len(parent) != 4 or not parent.isdecimal() or source not in ("flux", "qwen"):
        raise ValueError((parent, source))
    if checkpoint not in ("model", "minute_05", "minute_15"):
        raise ValueError(checkpoint)
    return DESTINATION / f"target_{parent}_{source}_{checkpoint}"


def fidelity(
    values: torch.Tensor, reference: torch.Tensor, scale: torch.Tensor
) -> dict[str, float]:
    """Normalized [N,32,H,W] predictions and targets plus [1,32,1,1] residual scale to MSE and relative RMS."""
    errors = values - reference
    return dict(
        normalized_mse=errors.square().mean().item(),
        raw_mse=(errors * scale).square().mean().item(),
        relative_rms=(values.norm() / reference.norm()).item(),
    )


def solve(
    values: torch.Tensor, reference: torch.Tensor, scale: torch.Tensor, method: str
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Fit [N,32*K,H,W] velocity features to [N,32,H,W] residuals, plus [1,32,1,1] scale.

    Returns [32,32*(K+1),k,k] and [32] bias including a zero noise coefficient, and holdout errors.
    """
    weight, bias = regress(values[:TRAIN], reference[:TRAIN], method)
    predicted = project(values[TRAIN:], weight, bias)
    padded = torch.cat((torch.zeros_like(weight[:, :32]), weight), dim=1)
    return padded, bias, fidelity(predicted, reference[TRAIN:], scale)


@torch.no_grad()
def calibrate(parent: str, checkpoint: str) -> None:
    start = time.monotonic()
    run = load_run(ROOT / "runs" / f"run_{parent}.py")
    if run.steps != 30 or run.shift != 2.0:
        raise ValueError("This diagnostic expects an ordinary flow model")
    folder = folder_for(parent, run.source, checkpoint)
    folder.mkdir(exist_ok=True, parents=True)
    file = run.directory() / "checkpoints" / f"{checkpoint}.safetensors"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    data = Pairs(run.source, SEED)
    indices = data.random.choice(20000, COUNT, replace=False)
    starts = data.random.integers(0, (128 - SIDE) // 16 + 1, size=(COUNT, 2)) * 16
    settings = dict(weights=checkpoint, steps=1, shift=1.0, temperature=0.0, seed=0)
    engine = run.sampler(run.efforts[0], settings, False)
    engine(data.read(run.source, indices[:BATCH]), 1)
    torch.cuda.synchronize()
    warmup = time.monotonic() - start
    scale = engine.coordinates.stats["residual"].cpu()
    all_targets = []
    features = {sigma: [] for sigma in (0.0, *GRID)}
    verification = {}
    for offset in range(0, COUNT, BATCH):
        window = slice(offset, offset + BATCH)
        inputs = data.read(run.source, indices[window])
        _, base = engine.coordinates.prepare(inputs)
        raw = data.read("ay", indices[window])
        all_targets.append(gather(engine.coordinates.residual(raw, base), starts[window]))
        engine(inputs, 1)
        first = engine.output.to(dtype=torch.float32, copy=True)
        for sigma in features:
            values = [first]
            if sigma:
                values.append(velocity(engine, (sigma - 1.0) * first, sigma))
            design = torch.cat(values, dim=1)
            features[sigma].append(gather(design, starts[window]))
            if window.stop == COUNT:
                initial = torch.zeros_like(first, memory_format=torch.contiguous_format)
                verification[sigma] = torch.cat([initial, *values], dim=1)
    torch.cuda.synchronize()
    generation = time.monotonic() - start - warmup
    reference = torch.cat(all_targets)
    records = []
    for sigma, batches in features.items():
        values = torch.cat(batches)
        for method in ("scalar", "diagonal", "dense", "spatial"):
            timestamp = time.monotonic()
            weight, bias, validation = solve(values, reference, scale, method)
            label = f"{method}_{sigma:g}"
            record = dict(
                directory=folder.name,
                label=label,
                teacher=digest,
                parent=parent,
                checkpoint=checkpoint,
                source=run.source,
                sigma=sigma,
                temperature=0.0,
                calls=2 if sigma else 1,
                method=method,
                parameters=weight.numel() + bias.numel(),
                validation=validation,
                readout_seconds=time.monotonic() - timestamp,
            )
            records.append(record)
            save_file(dict(weight=weight, bias=bias), folder / f"{label}.safetensors")
            (folder / f"{label}.json").write_text(json.dumps(record, indent=2))
    selected = {}
    for calls in (1, 2):
        eligible = [row for row in records if row["calls"] == calls]
        best = min(eligible, key=lambda row: row["validation"]["raw_mse"])
        selected[str(calls)] = best["label"]
        print(best["label"], best["validation"], flush=True)
        adapter = Readout(engine, best)
        result = adapter(inputs, calls)
        expected = project(verification[best["sigma"]], adapter.weight, adapter.bias)
        torch.testing.assert_close(
            result, engine.coordinates.restore(expected, base), rtol=0, atol=0
        )
    summary = dict(
        parent=parent,
        checkpoint=checkpoint,
        source=run.source,
        seed=SEED,
        training_images=TRAIN,
        full_images=COUNT,
        indices=indices.tolist(),
        starts=starts.tolist(),
        regression_side=SIDE,
        image_evaluations=COUNT * len(features),
        verification_evaluations=3 * BATCH,
        warmup_seconds=warmup,
        trajectory_seconds=generation,
        total_seconds=time.monotonic() - start,
        selected=selected,
        records=records,
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(folder.name, round(summary["total_seconds"], 3), "s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent")
    parser.add_argument(
        "--checkpoint", default="model", choices=("model", "minute_05", "minute_15")
    )
    arguments = parser.parse_args()
    if not arguments.parent.isdecimal() or len(arguments.parent) != 4:
        parser.error("Use a four-digit translator run ID")
    calibrate(arguments.parent, arguments.checkpoint)


if __name__ == "__main__":
    main()
