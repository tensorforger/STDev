"""Measure opacity complexity in one 8×8 cell and quantify the hidden-fill shortcut."""

import json
from pathlib import Path

import numpy as np
import torch

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

DATASET = "rgba_layers_v1"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "capacity"
WIDTHS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
TRAIN = ("text", "art", "cutout", "soft", "effects", "fur")
PROBABILITY = (0.25, 0.18, 0.12, 0.15, 0.05, 0.25)


def read(folder: Path) -> tuple[np.ndarray, np.ndarray, str]:
    path = folder / DATASET
    source = json.loads((path / "manifest.json").read_text())
    values = np.load(path / "rgba.npy", mmap_mode="c")
    return values, np.asarray([x["kind"] for x in source["assets"]]), source["sha256"]


def cells(images: torch.Tensor) -> torch.Tensor:
    """[B,256,256,4] byte RGBA to an array of [B*1024,64] FP32 opacity cells in [0,1]."""
    return images[..., 3].reshape(-1, 32, 8, 32, 8).transpose(2, 3).reshape(-1, 64).float() / 255


def basis() -> tuple[torch.Tensor, dict]:
    """Estimate 63 within-block PCs plus an explicit constant coordinate as a [64,64] FP64 basis."""
    data, groups, digest = read(TRAINING_DATA_DIRECTORY)
    rng = np.random.default_rng(7634)
    gram = torch.zeros((64, 64), dtype=torch.float64)
    for name, p in zip(TRAIN, PROBABILITY, strict=True):
        indices = np.flatnonzero(groups == name)
        choice = rng.choice(indices, int(4000 * p), replace=True)
        for start in range(0, len(choice), 40):
            ids = choice[start : start + 40]
            samples = torch.from_numpy(data[ids, rng.integers(4, size=len(ids))])
            alpha = cells(samples).double()
            centered = alpha - alpha.mean(1, keepdim=True)
            gram += centered.T @ centered
    constant = torch.ones((64, 1), dtype=torch.float64) / 8
    eigen, vectors = torch.linalg.eigh(gram / 4096000)
    modes = torch.cat((constant, vectors[:, 1:].flip(1)), 1)
    torch.testing.assert_close(
        modes.T @ modes, torch.eye(64, dtype=torch.float64), rtol=1e-8, atol=1e-8
    )
    return modes, dict(training=digest, seed=7634, variance=eigen.flip(0).tolist())


def evaluate(images: np.ndarray, ids: np.ndarray, modes: torch.Tensor) -> dict:
    """Unclipped best least-squares linear projections in fixed coordinates plus two trivial RGB cues."""
    energies = torch.zeros(64, dtype=torch.float64)
    sites = 0
    nonconstant = 0
    visible, missing, spill = 0, 0, 0
    errors = torch.zeros(2, dtype=torch.float64)
    for start in range(0, len(ids), 32):
        batch = torch.from_numpy(images[ids[start : start + 32]]).reshape(-1, 256, 256, 4)
        alpha = cells(batch).double()
        energies += (alpha @ modes).square().sum(0)
        nonconstant += int((alpha.amax(1) > alpha.amin(1)).sum())
        a = batch[..., 3]
        mask = a > 0
        cue = (batch[..., :3] != 128).any(-1)
        visible += int(mask.sum())
        missing += int((mask & ~cue).sum())
        spill += int((~mask & cue).sum())
        sites += a.numel()
        values = a.float() / 255
        errors[0] += (cue.float() - values).abs().sum(dtype=torch.float64)
        errors[1] += ((a > 127).float() - values).abs().sum(dtype=torch.float64)
    return dict(
        pixels=sites,
        variable_fraction=nonconstant / (sites / 64),
        positive=visible / sites,
        missed_fraction=missing / max(1, visible),
        false_positive_fraction=spill / max(1, sites - visible),
        cue_mae=float(errors[0]) / sites,
        binary_oracle_mae=float(errors[1]) / sites,
        rms={str(k): float((energies[k:].sum() / sites).sqrt()) for k in WIDTHS},
        above_mean_explained={
            str(k): float(energies[1:k].sum() / energies[1:].sum()) for k in WIDTHS
        },
    )


def main() -> None:
    torch.set_num_threads(5)
    OUT.mkdir(exist_ok=True, parents=True)
    modes, metadata = basis()
    np.save(OUT / "modes.npy", modes.numpy())
    images, labels, metadata["holdout"] = read(BENCHMARK_DATA_DIRECTORY)
    records = {}
    for name in sorted(np.unique(labels)):
        keys = np.flatnonzero(labels == name)
        row = evaluate(images, keys, modes)
        records[str(name)] = row
        print(
            name,
            "variable, missed, cue MAE",
            *[round(row[x], 5) for x in ("variable_fraction", "missed_fraction", "cue_mae")],
            "RMS 1/4/8/16",
            *[round(row["rms"][str(k)], 5) for k in (1, 4, 8, 16)],
            flush=True,
        )
    (OUT / "linear.json").write_text(
        json.dumps(dict(metadata=metadata, groups=records), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
