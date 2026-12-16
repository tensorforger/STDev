"""Plot paired validation curves and the 48-hour extrapolation."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fit import OUT


def main() -> None:
    rows = list(csv.DictReader((OUT / "curves.csv").open()))
    candidates = list(csv.DictReader((OUT / "candidates.csv").open()))
    colors = [
        "#73254F",
        "#B2365F",
        "#D5672D",
        "#ECAC19",
        "#7D9536",
        "#138B84",
        "#2870AE",
        "#272D6F",
    ]
    fig, (curves, budget) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis in (curves, budget):
        axis.spines[["right", "top"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#bcc5cf")
        axis.tick_params(length=0, pad=7)
        axis.grid(axis="y", alpha=0.3)
    for index, color in enumerate(colors):
        values = [row for row in rows if int(row["index"]) == index]
        minutes = [float(r["seconds"]) / 60 for r in values]
        data = [float(r["loss"]) for r in values]
        curves.plot(minutes, data, color=color, lw=2, label=f"{float(values[0]['million']):.2f}M")
    curves.legend(ncol=2, frameon=False, fontsize=9)
    curves.axvspan(30, 60, color="#5A829E", alpha=0.06)
    curves.text(31, 0.90, "Learning-rate decay", color="#5B6C7C", fontsize=9)
    curves.set(xlabel="Training minutes per GPU", ylabel="Held-out velocity MSE", xlim=(0, 60))
    curves.set_title(
        "Measured on the same 1,024 RGBA pairs", loc="left", fontsize=12, weight="bold", pad=14
    )
    sizes = np.array([float(r["million"]) for r in candidates])
    subset = sizes >= 100
    measured = np.array([r["measured"] == "True" for r in candidates])
    for name, label, color in [
        ("main", "Joint fit", "#272D6F"),
        ("late", "From 15 minutes", "#138B84"),
        ("no_schedule", "Without decay term", "#D5672D"),
    ]:
        losses = np.array([float(r[name]) for r in candidates])
        deltas = (losses / losses.min() - 1) * 100
        budget.plot(sizes[subset], deltas[subset], ".-", label=label, color=color, lw=2)
        budget.scatter(
            sizes[measured], deltas[measured], s=40, facecolor=color, edgecolor="white", zorder=3
        )
    budget.axvline(270.87, ls=":", color="#797979", label="Largest training trial")
    if measured.any():
        budget.scatter([], [], s=40, color="#687684", label="Measured DDP rate")
    budget.set(
        xscale="log",
        xlabel="Parameters (millions)",
        ylabel="Predicted MSE above each fit’s best candidate (%)",
    )
    budget.minorticks_off()
    ticks = [110, 150, 200, 271, 375, 502, 700]
    budget.set_xticks(ticks, labels=[str(t) for t in ticks])
    budget.set_title(
        "Estimated after 48 hours with online encoding",
        loc="left",
        fontsize=12,
        weight="bold",
        pad=14,
    )
    budget.legend(frameon=False, fontsize=9)
    fig.savefig(OUT / "scaling.png", dpi=170)


if __name__ == "__main__":
    main()
