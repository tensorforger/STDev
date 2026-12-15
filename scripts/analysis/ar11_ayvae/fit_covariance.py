"""Fit one-call linear translator heads with a chosen degree of residual covariance matching."""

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
from fit_readout import DESTINATION
from fit_target_readout import (
    BATCH,
    COUNT,
    ROOT,
    SEED,
    SIDE,
    TRAIN,
    Pairs,
    Readout,
    fidelity,
    gather,
    project,
)

STRENGTHS = {"linear": 0.0, "half": 0.5, "matched": 1.0}


def folder_for(parent: str, source: str, weights: str = "model") -> Path:
    if len(parent) != 4 or not parent.isdecimal() or source not in ("flux", "qwen"):
        raise ValueError((parent, source))
    if weights not in ("model", "minute_05", "minute_15"):
        raise ValueError(weights)
    return DESTINATION / f"covariance_{parent}_{source}_{weights}"


def centered(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU [N,C,H,W] predictions to float64 [N*H*W,C] centered values and [C] channel means."""
    pixels = values.movedim(1, -1).flatten(0, 2).double()
    average = pixels.mean(0)
    return pixels - average, average


def covariance_gap(estimate: torch.Tensor, reference: torch.Tensor) -> float:
    """Relative Frobenius norm of the covariance difference for two [N,C,H,W] batches."""
    first, _ = centered(estimate)
    second, _ = centered(reference)
    target = second.T @ second
    return ((first.T @ first - target).norm() / target.norm()).item()


def projections(
    values: torch.Tensor, reference: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Center CPU [N,C,H,W] pairs, return two [C,C] maps on row vectors and both [C] means.

    The first map minimizes squared error. The second minimizes the same error
    subject to matching the target channel covariance, using an orthogonal
    Procrustes solve between whitened model predictions and colored targets.
    Both assume nonsingular empirical covariances.
    """
    if values.shape != reference.shape or values.ndim != 4:
        raise ValueError((values.shape, reference.shape))
    features, feature_mean = centered(values)
    target, target_mean = centered(reference)
    source_factor = torch.linalg.cholesky(features.T @ features)
    target_factor = torch.linalg.cholesky(target.T @ target)
    cross = features.T @ target
    regression = torch.cholesky_solve(cross, source_factor)
    moment = torch.linalg.solve_triangular(source_factor, cross @ target_factor, upper=False)
    left, _, right = torch.linalg.svd(moment, full_matrices=False)
    constrained = torch.linalg.solve_triangular(
        source_factor.T, left @ right @ target_factor.T, upper=True
    )
    return regression, constrained, feature_mean, target_mean


def coefficients(
    maps: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], fraction: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two [C,C] projections and [C] means to a [C,C,1,1] FP32 kernel and [C] bias."""
    if not 0 <= fraction <= 1:
        raise ValueError(fraction)
    simple, constrained, source, target = maps
    transform = simple.lerp(constrained, fraction)
    bias = target - source @ transform
    return transform.T.float().contiguous()[:, :, None, None], bias.float()


@torch.no_grad()
def calibrate(parent: str, checkpoint: str) -> None:
    start = time.monotonic()
    run = load_run(ROOT / "runs" / f"run_{parent}.py")
    if run.source not in ("qwen", "flux") or run.steps not in (1, 30) or len(run.efforts) != 1:
        raise ValueError("Choose a single-effort translator")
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
    targets = []
    features = []
    for offset in range(0, COUNT, BATCH):
        window = slice(offset, offset + BATCH)
        inputs = data.read(run.source, indices[window])
        _, base = engine.coordinates.prepare(inputs)
        raw = data.read("ay", indices[window])
        targets.append(gather(engine.coordinates.residual(raw, base), starts[window]))
        engine(inputs, 1)
        first = engine.output.to(dtype=torch.float32, copy=True)
        features.append(gather(first, starts[window]))
    torch.cuda.synchronize()
    generation = time.monotonic() - start - warmup
    reference = torch.cat(targets)
    values = torch.cat(features)
    maps = projections(values[:TRAIN], reference[:TRAIN])
    records = []
    for label, amount in STRENGTHS.items():
        weight, bias = coefficients(maps, amount)
        fitted = project(values, weight, bias)
        validation = fidelity(fitted[TRAIN:], reference[TRAIN:], scale)
        validation["covariance_gap"] = covariance_gap(fitted[TRAIN:], reference[TRAIN:])
        train_gap = covariance_gap(fitted[:TRAIN], reference[:TRAIN])
        if amount == 1 and train_gap >= 1e-5:
            raise RuntimeError(f"Covariance mismatch on training rows {train_gap}")
        padded = torch.cat((torch.zeros_like(weight), weight), 1)
        record = dict(
            directory=folder.name,
            label=label,
            teacher=digest,
            parent=parent,
            checkpoint=checkpoint,
            source=run.source,
            sigma=0.0,
            temperature=0.0,
            calls=1,
            fraction=amount,
            parameters=padded.numel() + bias.numel(),
            validation=validation,
            training_covariance_gap=train_gap,
        )
        records.append(record)
        save_file(dict(weight=padded, bias=bias), folder / f"{label}.safetensors")
        (folder / f"{label}.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        adapter = Readout(engine, record)
        actual = adapter(inputs, 1)
        initial = torch.zeros_like(first, memory_format=torch.contiguous_format)
        expected = project(torch.cat((initial, first), 1), adapter.weight, adapter.bias)
        torch.testing.assert_close(
            actual, engine.coordinates.restore(expected, base), rtol=0, atol=0
        )
        print(label, validation, flush=True)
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
        image_evaluations=COUNT,
        verification_evaluations=BATCH * len(STRENGTHS),
        warmup_seconds=warmup,
        trajectory_seconds=generation,
        total_seconds=time.monotonic() - start,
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
