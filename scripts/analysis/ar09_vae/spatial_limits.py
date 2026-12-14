"""Bound spatial variation under pointwise channel changes at a specified effective rank."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.linalg import hadamard
from scipy.optimize import minimize

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from generation import IMAGE, INK, MUTED, PAPER, ROOT
from spatial_basis import BASIS, cache_file, moments, pack, validate

COLORS = ("#1F385B", "#AD3054", "#257EBB", "#00836A", "#CE5E23", "#8153A2")


def optimum(values: np.ndarray, rank: float) -> np.ndarray:
    """Get nonnegative weights summing to one on sorted differences, with squared norm at most 1/rank."""
    assert np.all(np.diff(values) >= 0) and 1 <= rank <= len(values)
    tied = values <= values[0] + 1e-12
    if rank <= tied.sum():
        return tied / tied.sum()
    for count in range(int(np.ceil(rank)), len(values) + 1):
        centered = values - values[:count].mean()
        multiplier = np.sqrt(max(0, 1 / rank - 1 / count) / (centered[:count] @ centered[:count]))
        candidate = 1 / count - multiplier * centered
        if count < len(values) and candidate[count] > 1e-12:
            continue
        assert candidate[count - 1] >= -1e-10
        weights = np.maximum(candidate, 0)
        np.testing.assert_allclose(
            [weights.sum(), weights @ weights], [1, 1 / rank], atol=1e-10, rtol=0
        )
        return weights
    raise AssertionError((values, rank))


def max_rank(values: np.ndarray, target: float) -> float | None:
    if values[0] > target:
        return None
    if values.mean() <= target:
        return float(len(values))
    low, high = 1.0, float(len(values))
    for _ in range(40):
        rank = (low + high) * 0.5
        if values @ optimum(values, rank) <= target:
            low = rank
        else:
            high = rank
    return low


def verify(values: np.ndarray, rank: float) -> None:
    """Compare the closed form to a constrained numerical optimizer and random positive matrices."""
    weights = optimum(values, rank)
    ideal = weights @ values
    result = minimize(
        lambda x: x @ values,
        np.full(len(values), 1 / len(values)),
        jac=lambda x: values,
        bounds=[(0, 1)] * len(values),
        method="SLSQP",
        constraints=[
            dict(type="eq", fun=lambda x: x.sum() - 1, jac=lambda x: np.ones_like(x)),
            dict(type="ineq", fun=lambda x: 1 / rank - x @ x, jac=lambda x: -2 * x),
        ],
        options=dict(ftol=1e-11, maxiter=240),
    )
    assert result.success or result.message.startswith("Positive directional derivative")
    np.testing.assert_allclose(result.fun, ideal, atol=2e-8, rtol=0)
    assert (
        np.all(result.x >= -1e-9)
        and abs(result.x.sum() - 1) < 1e-8
        and result.x @ result.x <= 1 / rank + 1e-8
    )
    rng = np.random.default_rng(81462)
    for _ in range(20):
        matrix = rng.normal(size=(len(values), len(values)))
        gram = matrix.T @ matrix
        gram /= np.trace(gram)
        effective = 1 / (gram**2).sum()
        assert gram.diagonal() @ values >= optimum(values, effective) @ values - 1e-10
    mixed = hadamard(len(values)) * np.sqrt(weights)
    covariance = mixed @ mixed.T
    np.testing.assert_allclose(covariance.diagonal(), 1)
    np.testing.assert_allclose(np.trace(covariance) ** 2 / (covariance**2).sum(), rank)


def heldout(name: str, record: dict, weights: np.ndarray) -> tuple[float, float, float]:
    """Evaluate the training-set minimizer on validation, retaining its original channel weights."""
    data = torch.load(cache_file(name), weights_only=True, map_location="cpu", mmap=True)
    validate(name, data)
    assert (
        data["weights_sha256"] == record["weights"] and data["dataset_sha256"] == record["dataset"]
    )
    validation = (data["validation"] - data["center"]) / data["deviation"]
    _, variance, steps = moments(pack(validation))
    covariance = variance.numpy()
    gradients = steps.numpy()
    transform = np.asarray(record["smooth"]["transform"])
    a, b = np.split(transform, 2)
    orthogonal = hadamard(16) / 4
    directions = np.vstack((orthogonal.T @ (a + b) / 6, orthogonal.T @ (a - b) / 2)) * np.sqrt(10)
    mixed = hadamard(32) * np.sqrt(weights)
    matrix = mixed @ directions
    changed = matrix @ covariance @ matrix.T
    return (
        np.trace(gradients) / np.trace(covariance),
        np.trace(matrix @ gradients @ matrix.T) / np.trace(changed),
        np.trace(changed) ** 2 / (changed**2).sum(),
    )


def bounds(name: str, record: dict, reference: dict, check: bool) -> dict:
    energies = np.array(record["energies"])
    rank = reference["native"]["rank"]
    native = record["native"]
    weights = optimum(energies, rank)
    if check:
        verify(energies, rank)
        verify(energies, 6.42)
    raw, validation, test_rank = heldout(name, record, weights)
    return dict(
        name=name,
        native_rank=native["rank"],
        native=native["difference"],
        lower_same=energies @ optimum(energies, native["rank"]),
        lower_reference=energies @ weights,
        maximum_rank=max_rank(energies, reference["native"]["difference"]),
        positive=int(np.sum(weights > 1e-9)),
        validation=raw,
        validation_weighted=validation,
        validation_rank=test_rank,
    )


def chart(records: dict, rows: list[dict], tag: str) -> None:
    reference = records["flux2"]["native"]
    ranks = np.linspace(1, 32, 125)
    fig, axes = plt.subplots(
        1, 2, width_ratios=[1.35, 1], figsize=(14.5, 7.7), dpi=140, facecolor=PAPER
    )
    fig.subplots_adjust(
        left=0.063,
        right=0.966,
        top=0.75,
        bottom=0.245,
        wspace=0.21,
    )
    fig.text(
        0.055,
        0.907,
        "How much can a change of latent channels smooth the grid?",
        fontsize=20.1,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.055,
        0.854,
        "Imagenette 128²   /   37,876 training views   /   Neighbor differences in latent space   /   Lower values mean smoother codes",
        fontsize=11.4,
        color=MUTED,
    )
    for axis in axes:
        axis.grid(axis="y", color="#DEE7F0")
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED)
        for border in axis.spines.values():
            border.set_color("#D5DFE8")
    a, b = axes
    a.set_title(
        "Smallest possible difference at each rank",
        fontsize=13.1,
        color=INK,
        weight="bold",
        loc="left",
        pad=12,
    )
    a.set_xlabel("Minimum effective rank", color=MUTED, labelpad=9)
    a.set_ylabel("Mean squared difference / variance", color=MUTED, labelpad=9)
    a.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    b.set_title(
        "Best case at the FLUX.2 rank", fontsize=13.1, color=INK, weight="bold", loc="left", pad=12
    )
    b.set_xlabel("Mean squared difference / variance", color=MUTED, labelpad=9)
    b.set_yticks(
        range(len(rows)),
        ["FLUX.2" if r["name"] == "flux2" else r["name"].upper() for r in rows],
        fontsize=10,
        color=INK,
    )
    b.set_ylim(len(rows) - 0.42, -0.57)
    b.set_xlim(0, max(row["lower_reference"] for row in rows) * 1.20)
    a.axvline(reference["rank"], color="#9BAEC1", ls="--", lw=1.6)
    a.axhline(reference["difference"], color="#9BAEC1", ls=":", lw=1.6)
    b.axvline(reference["difference"], color=INK, ls=":", lw=1.5, zorder=3)
    for i, (row, color) in enumerate(zip(rows, COLORS, strict=False)):
        label = row["name"]
        energies = np.array(records[label]["energies"])
        values = [energies @ optimum(energies, rank) for rank in ranks]
        assert np.min(np.diff(values)) > -1e-10
        a.plot(
            ranks,
            values,
            color=color,
            lw=2.2,
            label="FLUX.2" if label == "flux2" else label.upper(),
        )
        a.scatter(row["native_rank"], row["native"], s=74, color=color, edgecolor="white", zorder=4)
        width = row["lower_reference"]
        b.barh(i, width, height=0.56, color=color)
        b.text(0.04, i, f"{width:.3f}", va="center", fontsize=11.2, weight="bold", color="white")
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="lower center",
        ncol=6,
        bbox_to_anchor=(0.5, 0.086),
        fontsize=11,
        frameon=False,
        labelcolor=INK,
    )
    fig.text(
        0.055,
        0.048,
        f"Dots show the native DiT inputs.   Dashed line   /   FLUX.2 rank {reference['rank']:.2f}      Dotted line   /   FLUX.2 native difference {reference['difference']:.3f}      Bounds allow zero weights.",
        color=MUTED,
        fontsize=10.6,
    )
    target = IMAGE / f"channel-limits-{tag}.png"
    fig.savefig(target)
    plt.close(fig)
    print(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assert "flux2" in args.models and len(set(args.models)) == len(args.models) <= len(COLORS)
    records = {n: json.loads((BASIS / f"{n}.json").read_text()) for n in args.models}
    rows = []
    for name, record in records.items():
        row = bounds(name, record, records["flux2"], args.check)
        print(
            name, *(None if x is None else round(x, 4) for x in list(row.values())[1:]), flush=True
        )
        rows.append(row)
    tag = "-".join(args.models)
    with (ROOT / f"channel-limits-{tag}.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    chart(records, rows, tag)


if __name__ == "__main__":
    main()
