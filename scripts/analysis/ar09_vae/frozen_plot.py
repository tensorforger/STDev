"""Plot RGB reconstruction, texture, noise and the border intervention on the held-out images."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from frozen_curve import IMAGES, PAIRS, ROOT, read

COLORS = {"kvae": "#ac5125", "0133": "#006965"}
KEYS = {"kvae": "Released KVAE", "0133": "Local 0133"}


def plot() -> None:
    rows = read(ROOT / "summary_curves.json")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout=None)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.81, bottom=0.15, wspace=0.24, hspace=0.48)
    font = "#17283c"
    fig.patch.set_facecolor("#f6f8fa")
    fig.text(
        0.055,
        0.939,
        "What a local decoder recovers from frozen KVAE codes",
        size=23,
        weight="bold",
        color=font,
    )
    fig.text(
        0.055,
        0.899,
        "24 held-out 4KLSDB photographs   /   1024² RGB   /   Posterior means   /   CPU float32   /   Each curve follows one decoder",
        size=12,
        color="#41546a",
    )
    handles = []
    for ax, (col, title, axis) in zip(
        axes.flat,
        [
            (0, "A    Reconstruction", "Mean PSNR (dB)"),
            (2, "B    Fine detail aligned with the source", "High-band correlation"),
            (1, "C    Amount of fine detail", "High-band power / original power"),
            (4, "D    Grid under 10% latent noise", "Boundary / interior RMS gradient"),
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=12, color=font, weight="bold", fontsize=14)
        ax.set_facecolor("white")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cdd7de")
        ax.grid(axis="y", color="#e2e8ee", lw=0.8)
        ax.set_ylabel(axis, color="#43556a", fontsize=11)
        ax.set_xticks([10, 20, 30], ["10 min", "20 min", "30 min"])
        ax.tick_params(length=0, pad=7, colors="#42546a")
        ax.set_xlim(8, 38)
        values = []
        for parent, children in PAIRS.items():
            color = COLORS[parent]
            for idx, name in enumerate(children):
                y = [rows[f"{name}_{t}"][col] for t in (10, 20, 30)]
                values += y
                line = ax.plot(
                    [10, 20, 30],
                    y,
                    marker=("o", "s")[idx],
                    lw=2.3,
                    color=color,
                    ms=7,
                    linestyle=("-", "--")[idx],
                    label=f"{name}   {KEYS[parent]}  +  {(10, 30)[idx]}M",
                )[0]
                if col == 0:
                    handles.append(line)
            base = rows[f"{parent}_0"][col]
            values.append(base)
            ax.plot([9, 30.5], [base, base], color=color, lw=1.2, alpha=0.7, ls=":")
            ax.scatter(
                [33 if parent == "kvae" else 36],
                [base],
                s=62,
                color=color,
                marker="D",
                edgecolors="white",
                zorder=4,
            )
        if col == 4:
            ax.axhline(1, lw=1, color="#78899a")
            values.append(1.0)
        delta = max(float(np.ptp(values)) * 0.12, 1.0e-4)
        ax.set_ylim(min(values) - delta, max(values) + delta)
    fig.legend(
        handles=handles,
        ncols=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.047),
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.5,
        0.026,
        "Diamonds show each matching original decoder. Fine detail uses luma at 3/8 to 1/2 cycles per pixel. A grid ratio near 1 indicates little boundary excess.",
        ha="center",
        size=10,
        color="#42546a",
    )
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "training.png", dpi=132)
    plt.close(fig)


def normalization() -> None:
    """Compare matched center changes when only the outer frame of each photo differs."""
    charts = [
        ("encoder", "Central latent change", "RMS in raw channel units", 0.19),
        ("0140", "0140  ·  10M WiT", "RMS in RGB levels", 5.9),
        ("0142", "0142  ·  30M WiT", "RMS in RGB levels", 5.9),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.1))
    fig.patch.set_facecolor("#f6f8fa")
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.18, top=0.69, wspace=0.31)
    fig.text(
        0.045,
        0.895,
        "How the edge of a photo changes the center",
        fontsize=23,
        weight="bold",
        color="#17283c",
    )
    fig.text(
        0.045,
        0.79,
        "Released KVAE encoder    /    12 paired 1024² photos    /    Swap the outer 128 pixels and measure the center 128²    /    CPU float32",
        fontsize=12,
        color="#41546a",
    )
    labels = ["Neither", "GroupNorm only", "Attention K and V only", "Both"]
    for idx, (ax, (name, title, unit, limit)) in enumerate(zip(axes, charts, strict=True)):
        row = read(ROOT / "normalization" / f"{name}.json")["rms"]
        vals = [row[key] for key in ("changed", "hold_norm", "hold_kv", "hold_both")]
        bars = ax.barh(
            range(4), vals, height=0.55, color=["#546783", "#08776c", "#b36539", "#1a354e"]
        )
        ax.invert_yaxis()
        ax.set_yticks(range(4), labels if idx == 0 else [""] * 4)
        ax.tick_params(length=0, pad=8, colors="#42546a", labelsize=11)
        ax.set_xlim(0, limit)
        ax.set_title(title, fontsize=14, color="#17283c", pad=16, loc="left", weight="bold")
        ax.set_xlabel(unit, labelpad=9, fontsize=11, color="#42546a")
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.8, color="#e2e8ee")
        ax.spines[:].set_visible(False)
        for rect, val in zip(bars, vals, strict=True):
            label = f"{val:.5f}" if val < 0.001 else f"{val:.3f}"
            ax.text(
                val + limit * 0.022,
                rect.get_y() + rect.get_height() / 2,
                label,
                va="center",
                fontsize=11,
                weight="bold",
                color="#17283c",
            )
    fig.text(0.028, 0.71, "Held at original values", fontsize=11, color="#42546a", weight="bold")
    fig.savefig(IMAGES / "normalization.png", dpi=132)
    plt.close(fig)


if __name__ == "__main__":
    plot()
    if (ROOT / "normalization" / "0142.json").exists():
        normalization()
