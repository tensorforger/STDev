"""Test whether a channel basis explains differences in a simple latent class probe."""

import argparse
import json
import sys

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
from common import RESULTS, TRAIN, VALIDATION, labels, write_json
from latent_probe import pooled, ridge
from transfer import views

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "channel_probe"


def statistics(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Get [N,D] means and [N,D,D] covariances of standardized [N,D,16,16] center-crop codes."""
    rows = codes.flatten(2).double()
    center = rows.mean(2)
    deviations = rows - center.unsqueeze(-1)
    return center, deviations @ deviations.mT / (rows.shape[-1] - 1)


def rotate(
    stats: tuple[torch.Tensor, torch.Tensor], change: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a fixed [D,P] linear projection to per-image [N,D] means and [N,D,D] covariances."""
    mean, covariance = stats
    return mean @ change, change.T @ (covariance @ change)


def basis(stats: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Whiten [N,D] image means and [N,D,D] within-image covariances using the total training covariance."""
    center, covariances = stats
    across = center - center.mean(0)
    between = across.T @ across / len(across)
    total = between + covariances.mean(0) * (255 / 256)
    variance, rotation = torch.linalg.eigh(total)
    assert variance.min() > 1e-8
    white = rotation * variance.rsqrt()
    values, directions = torch.linalg.eigh(white.T @ between @ white)
    assert values.min() >= 0 and values.max() <= 1
    matrix = white @ directions.flip(1)
    torch.testing.assert_close(
        matrix.T @ total @ matrix, torch.eye(len(total), dtype=torch.float64), atol=1e-9, rtol=0
    )
    return matrix, values.flip(0)


def simple(stats: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Map [N,D] image means and [N,D,D] covariance to [N,2D] means and standard deviations."""
    return torch.cat((stats[0], stats[1].diagonal(dim1=1, dim2=2).clamp_min(0).sqrt()), 1)


def full(stats: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [N,D,D] symmetric covariances into [N,D(D+1)/2] rows with preserved Frobenius products."""
    mean, covariance = stats
    i, j = torch.triu_indices(*covariance.shape[1:])
    weights = ((i != j).double() + 1).sqrt()
    return mean, covariance[:, i, j] * weights


def invariant_scores(
    train: tuple[torch.Tensor, torch.Tensor], val: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """Predict [M,10] ridge scores using two standardized feature blocks of [N,D] and [M,D]."""
    x, y = [], []
    for a, b in zip(full(train), full(val), strict=True):
        center = a.mean(0)
        scale = (a - center).square().mean().sqrt()
        x.append((a - center) / scale)
        y.append((b - center) / scale)
    design, test = torch.cat(x, 1), torch.cat(y, 1)
    target = torch.nn.functional.one_hot(labels(TRAIN), 10).double()
    bias = target.mean(0)
    covariance = design.T @ design
    fit = torch.linalg.solve(
        covariance + len(design) * 0.01 * torch.eye(len(covariance), dtype=torch.float64),
        design.T @ (target - bias),
    )
    return test @ fit + bias


def accuracy(scores: torch.Tensor) -> float:
    """Measure 10-way top-1 accuracy given [3925,10] scores in canonical validation order."""
    return float((scores.argmax(1) == labels(VALIDATION)).double().mean())


@torch.inference_mode()
def measure(name: str, check: bool) -> dict:
    train, val = views(name)
    a, b = statistics(train), statistics(val)
    native = ridge(simple(a), simple(b))
    parent = json.loads((RESULTS / name / "latent_probe.json").read_text())
    assert native == ridge(pooled(train), pooled(val)) == parent["class_mean_std"]
    del train, val
    transform, values = basis(a)
    x, y = rotate(a, transform), rotate(b, transform)
    scores = invariant_scores(x, y)
    result = dict(
        name=name,
        native=native,
        between=values.tolist(),
        full=accuracy(scores),
        predictions=scores.argmax(1).tolist(),
        subspaces={},
    )
    for width in (4, 8, 16, 24, 32):
        for label, slice_ in (("highest", slice(0, width)), ("lowest", slice(-width, None))):
            portion = transform[:, slice_]
            u, v = rotate(a, portion), rotate(b, portion)
            result["subspaces"][f"{label}_{width}"] = dict(
                diagonal=ridge(simple(u), simple(v)), full=accuracy(invariant_scores(u, v))
            )
    assert result["full"] == result["subspaces"]["highest_32"]["full"]
    if check:
        generator = torch.Generator().manual_seed(2689)
        matrix = torch.linalg.qr(torch.randn(32, 32, dtype=torch.float64, generator=generator))[
            0
        ] * torch.logspace(-1, 1, 32, dtype=torch.float64)
        swapped = rotate(a, matrix), rotate(b, matrix)
        fixed, _ = basis(swapped[0])
        replay = invariant_scores(rotate(swapped[0], fixed), rotate(swapped[1], fixed))
        difference = float((scores - replay).abs().max())
        assert difference < 1e-7
        result["invariance_error"] = difference
    write_json(OUTPUT / f"{name}.json", result)
    return result


def display(row: dict, reference: dict) -> None:
    inside = row["subspaces"]
    truth = labels(VALIDATION).numpy()
    change = (np.asarray(row["predictions"]) == truth).astype(float) - (
        np.asarray(reference["predictions"]) == truth
    )
    print(
        row["name"],
        *[
            round(v * 100, 2)
            for v in [
                row["native"],
                inside["highest_32"]["diagonal"],
                *[inside[f"highest_{k}"]["full"] for k in (4, 8, 16, 24)],
                inside["lowest_16"]["full"],
                row["full"],
                change.mean(),
                change.std(ddof=1) / np.sqrt(len(change)),
            ]
        ],
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    options = parser.parse_args()
    print(
        "VAE, native, rotated, full covariance on 4/8/16/24 leading and 16 trailing directions, full, gap to first, paired SE"
    )
    for index, name in enumerate(options.models):
        if options.report_only:
            row = json.loads((OUTPUT / f"{name}.json").read_text())
        else:
            row = measure(name, options.check)
        if not index:
            reference = row
        display(row, reference)


if __name__ == "__main__":
    main()
