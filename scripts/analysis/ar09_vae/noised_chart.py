"""Plot class readouts of noised latents beside their short-generation results."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stdev.paths import DEV_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS
from noised_probe import LEVELS, NOISE_SEEDS, OUTPUT, report

MAIN = ("flux2", "kvae", "0130", "0131", "0132", "0133")
STYLES = {
    "flux2": ("FLUX.2 full", "#23517f", "o"),
    "kvae": ("KVAE original", "#947bb5", "s"),
    "0130": ("0130  scratch", "#d04b29", "o"),
    "0131": ("0131  scratch + teacher", "#c58228", "v"),
    "0132": ("0132  local FLUX.2", "#616984", "D"),
    "0133": ("0133  local KVAE", "#058372", "s"),
}
COLORS = {"native": "#344d75", "smooth": "#008575", "rough": "#cb5938"}
DEST = DEV_DIRECTORY / "ar09_vae" / "images" / "noised-class-probe.png"
INK = "#142e43"
LOW = "#506b7e"


def records(name: str, mode: str) -> tuple[np.ndarray, float]:
    """Get accuracy percentages at each noise level and a separate real generation FID."""
    path = OUTPUT / f"{name}.json"
    record = json.loads(path.read_text())
    levels = np.asarray(
        [
            [p["accuracy"] for p in record["draws"][str(seed)]["results"][mode]]
            for seed in NOISE_SEEDS
        ]
    )
    key = name if mode == "native" else name + mode
    data = RESULTS / "quick" / key / "metrics.json"
    if not data.exists():
        data = RESULTS / key / "metrics.json"
    metrics = json.loads(data.read_text())
    point = metrics["points"][0] if "points" in metrics else metrics
    assert (
        point["samples"] == 3925
        and point["steps"] == 15136
        and metrics["seed"] == 910
        and metrics["ema"] == 0.999
    )
    return levels.mean(0) * 100, point["fid"]


def plot() -> None:
    report(list(MAIN))
    figure = plt.figure(figsize=(14.5, 8), dpi=128, facecolor="#f4f8fa")
    figure.text(
        0.048,
        0.93,
        "Which latent codes preserve class information under noise?",
        fontsize=22,
        weight="bold",
        color=INK,
    )
    figure.text(
        0.048,
        0.884,
        "Imagenette 128 px    /    3,925 held-out photos    /    Mean and covariance classifier refit at every noise level    /    Three matched draws",
        fontsize=12,
        color=LOW,
    )
    grid = figure.add_gridspec(
        2,
        2,
        left=0.07,
        right=0.96,
        top=0.76,
        bottom=0.22,
        width_ratios=[1.36, 1],
        wspace=0.25,
        hspace=0.66,
    )
    left = figure.add_subplot(grid[:, 0])
    right = [figure.add_subplot(grid[i, 1]) for i in range(2)]
    for axis in (left, *right):
        axis.set_facecolor("none")
        axis.set_xlim(-2, 102)
        axis.set_xticks([0, 25, 50, 75, 90, 100])
        axis.set_xticklabels(["0", "25", "50", "75", "90", "100%"])
        axis.grid(axis="y", color="#d2e0e6", linestyle="-", linewidth=0.75)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=7, colors=LOW, labelsize=10)
        for edge in axis.spines.values():
            edge.set_visible(False)
    left.set_title(
        "Class accuracy in the original coordinates",
        loc="left",
        pad=16,
        color=INK,
        fontsize=15,
        weight="bold",
    )
    left.set_ylim(0, 100)
    left.set_yticks(range(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)])
    for name in MAIN:
        label, color, marker = STYLES[name]
        y, _ = records(name, "native")
        left.plot(
            100 * np.array(LEVELS),
            y,
            marker=marker,
            ms=5,
            color=color,
            lw=2.3,
            label=label,
            linestyle="--" if name in ("flux2", "kvae") else "-",
        )
    left.legend(
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0, 0.015),
        fontsize=9.6,
        framealpha=0.95,
        edgecolor="none",
        facecolor="#f4f8fa",
        labelcolor=INK,
        borderpad=0.1,
        columnspacing=1.35,
    )
    for axis, name in zip(right, ("0130", "0131"), strict=True):
        axis.set_title(
            STYLES[name][0] + "   /   class accuracy",
            loc="left",
            pad=14,
            color=INK,
            fontsize=13.2,
            weight="bold",
        )
        maximum = 60 if name == "0130" else 90
        axis.set_ylim(0, maximum)
        axis.set_yticks([0, maximum / 2, maximum], ["0", f"{maximum // 2}% ", f"{maximum}%"])
        for mode, color in COLORS.items():
            curve, fid = records(name, mode)
            axis.plot(
                100 * np.asarray(LEVELS),
                curve,
                label=f"{mode.capitalize()}  ·  {fid:.1f}",
                color=color,
                lw=2.2,
                marker="o",
                ms=4,
            )
        axis.legend(
            loc="lower left",
            bbox_to_anchor=(0.005, -0.02),
            ncol=1,
            title="5-min DiT FID ↓",
            title_fontsize=9.2,
            fontsize=9.1,
            framealpha=0.94,
            edgecolor="none",
            facecolor="#f4f8fa",
            labelcolor=INK,
            borderpad=0.25,
        )
    figure.text(
        0.07,
        0.137,
        "Horizontal axis    /    Noise fraction t in (1 − t) × code + t × Gaussian noise. At 100% noise only the chance baseline remains.",
        color=INK,
        fontsize=12.4,
        weight="bold",
    )
    figure.text(
        0.07,
        0.082,
        "Smooth and rough weightings have the same training covariance. They differ in which spatial directions get 9× the signal power.",
        color=LOW,
        fontsize=11.4,
    )
    figure.text(
        0.07,
        0.044,
        "The separate FID uses decoded class-conditioned generations after 15,136 updates. Each point on the curves uses real photos and no decoder.",
        color=LOW,
        fontsize=11.4,
    )
    figure.savefig(DEST)
    plt.close(figure)
    print(DEST)


if __name__ == "__main__":
    plot()
