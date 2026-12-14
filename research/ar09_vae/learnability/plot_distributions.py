"""Visualize pooled absolute latent magnitudes and tail probabilities after scaling."""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DISPLAY, IMAGES, RESULTS, VAE_NAMES
from distributions import BINS_PER_UNIT
from plot import BACKGROUND, COLORS, INK, SUBTLE


def main() -> None:
    figure = plt.figure(figsize=(14, 8), dpi=140, facecolor=BACKGROUND)
    figure.text(
        0.055,
        0.923,
        "Same scale, different latent distributions",
        fontsize=23,
        weight="bold",
        color=INK,
    )
    figure.text(
        0.055,
        0.87,
        "37,876 Imagenette training views    /    32 channels at stride 8    /    "
        "Posterior means standardized separately in every channel",
        fontsize=12,
        color=SUBTLE,
    )
    grid = figure.add_gridspec(1, 2, left=0.064, right=0.966, top=0.72, bottom=0.245, wspace=0.18)
    body, tail = figure.add_subplot(grid[0]), figure.add_subplot(grid[1])
    for axis, title in [
        (body, "Density of absolute values"),
        (tail, "Values reaching each threshold (%)"),
    ]:
        axis.set_facecolor("white")
        axis.tick_params(length=0, pad=7, labelsize=10, colors=SUBTLE)
        axis.set_title(title, loc="left", pad=14, weight="bold", fontsize=14, color=INK)
        axis.set_xlabel("Distance from the mean, in standard deviations", color=SUBTLE, labelpad=9)
        for spine in axis.spines.values():
            spine.set_color("#D6E0E9")
        axis.grid(axis="y", color="#E5EBF2")
        axis.set_axisbelow(True)
    body.set_xlim(0, 3.5)
    tail.set_xlim(1, 5)
    tail.set_yscale("log")
    tail.set_ylim(0.000035, 60)
    values = [10, 1, 0.1, 0.01, 0.001, 0.0001]
    tail.set_yticks(values, [f"{val:g}%" for val in values])
    tail.minorticks_off()
    for name, color in zip(VAE_NAMES, COLORS, strict=True):
        record = json.loads((RESULTS / name / "distribution.json").read_text())
        counts = np.array(record["absolute_counts"]).sum(0)
        probabilities = counts / counts.sum()
        step = 5
        x = (np.arange(0, len(counts) - 1, step) + step / 2) / BINS_PER_UNIT
        y = probabilities[:-1].reshape(-1, step).sum(1) * BINS_PER_UNIT / step
        body.plot(x, y, label=DISPLAY[name], color=color, lw=2.5)
        tail.plot(
            np.arange(len(counts)) / BINS_PER_UNIT,
            np.cumsum(probabilities[::-1])[::-1] * 100,
            color=color,
            lw=2.5,
        )
    grid_x = np.linspace(0, 5, 301)
    body.plot(
        grid_x,
        math.sqrt(2 / math.pi) * np.exp(-0.5 * grid_x**2),
        color=INK,
        ls="--",
        lw=1.8,
        label="Standard normal",
    )
    tail.plot(
        grid_x, [100 * math.erfc(x / math.sqrt(2)) for x in grid_x], color=INK, ls="--", lw=1.8
    )
    body.set_ylim(bottom=0)
    tail.axvline(3, color="#BBC9D3", lw=1, linestyle=":")
    figure.legend(
        *body.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.046, 0.85),
        ncol=5,
        columnspacing=2,
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    figure.text(
        0.055, 0.103, "Beyond ±3 standard deviations", fontsize=13.5, color=INK, weight="bold"
    )
    for x, label, color in zip(
        [0.32, 0.45, 0.56, 0.67, 0.78],
        ["FLUX.2", "0022", "0031", "0034", "Normal"],
        [*COLORS, INK],
        strict=True,
    ):
        name = "flux2" if label == "FLUX.2" else label
        rate = (
            math.erfc(3 / 2**0.5)
            if label == "Normal"
            else json.loads((RESULTS / name / "distribution.json").read_text())["tail3"]
        )
        figure.text(x, 0.103, f"{label}  {rate:.2%}", fontsize=12, color=color, weight="bold")
    figure.text(
        0.055,
        0.045,
        "The curves pool all channels and spatial positions. The right axis is logarithmic. "
        "A matched histogram would still leave spatial and channel dependencies.",
        fontsize=10.6,
        color=SUBTLE,
    )
    figure.savefig(IMAGES / "dit-distributions.png")
    plt.close(figure)


if __name__ == "__main__":
    main()
