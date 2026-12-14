"""Show which categories the conditional DiTs learn at each matched checkpoint."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from analyze import correct_labels
from common import DISPLAY, IMAGES, MINUTES, RESULTS, VAE_NAMES, VALIDATION, labels, write_json
from metrics import FEATURES


def breakdown(correct: torch.Tensor, classes: torch.Tensor) -> list:
    """Per-category hit rates for [N] correctness indicators and [N] class labels."""
    return [float(correct[classes == category].mean()) for category in range(10)]


def draw(results: dict) -> None:
    classes = results["classes"]
    ink = "#162942"
    muted = "#4B5F73"
    figure = plt.figure(figsize=(16, 7.3), dpi=140, facecolor="#F5F7FA")
    figure.text(
        0.035,
        0.923,
        "Which classes do the generators learn?",
        color=ink,
        fontsize=22,
        weight="bold",
    )
    figure.text(
        0.035,
        0.862,
        "Imagenette 128 × 128    /    Share classified as the requested class (%)    /    "
        "3,925 generations per checkpoint    /    Higher is better",
        color=muted,
        fontsize=12,
    )
    grid = figure.add_gridspec(
        1,
        5,
        width_ratios=[1.05, 6, 6, 6, 6],
        left=0.123,
        right=0.98,
        top=0.75,
        bottom=0.18,
        wspace=0.10,
    )
    for position, name in enumerate(("real",) + VAE_NAMES):
        axis = figure.add_subplot(grid[0, position])
        matrix = np.array(results[name]).reshape(-1, 10).T * 100
        axis.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto", interpolation="nearest")
        axis.set_title(DISPLAY.get(name, "Real"), color=ink, weight="bold", fontsize=13, pad=14)
        axis.set_yticks(range(10), classes if position == 0 else [""] * 10)
        axis.set_xticks(range(matrix.shape[1]), MINUTES if position else ["Val"])
        axis.tick_params(length=0, pad=7, labelsize=10, colors=muted)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for row in range(10):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                axis.text(
                    col,
                    row,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    color="white" if value > 60 else ink,
                    weight="bold" if col == matrix.shape[1] - 1 else "normal",
                )
        axis.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
        axis.set_yticks(np.arange(-0.5, 10, 1), minor=True)
        axis.tick_params(which="minor", length=0)
        axis.grid(which="minor", color="#F5F7FA", linewidth=2)
    figure.text(0.56, 0.095, "Training minutes", color=muted, ha="center", fontsize=11)
    figure.text(
        0.035,
        0.035,
        "Predictions use the nearest training class center in Inception feature space.  "
        "The first column measures held-out real images.  Each cell uses all images of its class.",
        color=muted,
        fontsize=11,
    )
    figure.savefig(IMAGES / "dit-classes.png")
    plt.close(figure)


def main() -> None:
    cache = torch.load(FEATURES, map_location="cpu", weights_only=True)
    names = json.loads((VALIDATION / "manifest.json").read_text())["classes"]
    targets = labels(VALIDATION)
    predicted = (cache["real"] @ cache["centers"].T).argmax(1)
    reference = breakdown((predicted == targets).double(), targets)
    results = dict(classes=names, minutes=MINUTES, real=reference)
    for name in VAE_NAMES:
        path = RESULTS / name
        metrics = json.loads((path / "metrics.json").read_text())
        results[name] = []
        for time, point in zip(MINUTES, metrics["points"], strict=True):
            batch = torch.load(
                path / f"{time:02d}min_features.pt", map_location="cpu", weights_only=True
            )
            classes = batch["labels"]
            row = breakdown(
                correct_labels(batch, cache["centers"], point["class_accuracy"]), classes
            )
            accuracy = float((torch.tensor(row) * classes.bincount()).sum() / len(classes))
            assert abs(accuracy - point["class_accuracy"]) < 1e-4
            results[name].append(row)
        print(name, [round(x * 100, 1) for x in row])
    write_json(RESULTS / "classes.json", results)
    draw(results)


if __name__ == "__main__":
    main()
