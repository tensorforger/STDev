"""Plot measured response diagnostics, training trajectories and decoder transfer."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from frozen_curve import ROOT as PRIOR
from frozen_curve import read
from response_controls import BASE, IMAGES, ROOT, START, TRIALS

PAPER = "#f7f8fb"
INK = "#142942"
SUBTLE = "#435e76"
GRID = "#d2dde8"
ARMS = ("0144   Frozen", "0145   Gradual", "0146   Gaussian", "0147   Denoised")
COLORS = ("#6b7889", "#7041ad", "#c4551a", "#00766c")
MARKS = ("o", "D", "^", "s")


def heading(figure: plt.Figure, headline: str, details: str) -> None:
    figure.patch.set_facecolor(PAPER)
    figure.text(0.054, 0.938, headline, fontsize=22, color=INK, fontweight="bold", va="top")
    figure.text(0.055, 0.867, details, fontsize=12, color=SUBTLE, va="top")


def style(ax: plt.Axes, title: str) -> None:
    ax.set_facecolor(PAPER)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(labelsize=11, colors=SUBTLE, length=0, pad=7)
    ax.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", pad=14, fontsize=13.0, color=INK, fontweight="bold")


def save(fig: plt.Figure, name: str) -> None:
    IMAGES.mkdir(exist_ok=True, parents=True)
    file = IMAGES / name
    fig.savefig(file, dpi=140)
    plt.close(fig)
    print(file)


def structure() -> None:
    values = read(ROOT / "structure.json")
    rows = values["summary"]
    sigmas = values["settings"]["sigmas"]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 6.9))
    fig.subplots_adjust(left=0.071, right=0.965, top=0.65, bottom=0.24, wspace=0.25)
    heading(
        fig,
        "Equal noise levels move the latent codes in different directions",
        "4,096 training photographs   /   Matched RMS in every channel of every image   /   128 Axis predictions",
    )
    handles = []
    for column, (key, title, line) in enumerate(
        (
            ("correlation", "Alignment with the HR residual", 0),
            ("residual", "Remaining residual size", 1),
            ("hot_fraction", "Energy in top 10% of locations", 0.1),
        )
    ):
        ax = axes[column]
        style(ax, title)
        factor = 100 if key == "hot_fraction" else 1
        ax.axhline(line * factor, color="#91a2ae", linewidth=1.2, zorder=1)
        for group, final, color, legend in [
            ("white", "white_full", COLORS[2], "Gaussian"),
            ("steppe", "full", COLORS[3], "Four-step denoising"),
        ]:
            x = [rows[f"{group}_{s}"]["rms"] for s in sigmas]
            y = [rows[f"{group}_{s}"][key] * factor for s in sigmas]
            h = ax.plot(x, y, marker="o", lw=2.6, ms=8, label=legend, color=color)[0]
            m = ax.scatter(
                [rows[final]["rms"]],
                [rows[final][key] * factor],
                marker="D",
                s=92,
                color=color,
                label="Matched Gaussian" if group == "white" else "Actual Steppe prediction",
            )
            if not column:
                handles.extend((h, m))
        ax.set_xlim(0.08, 0.72)
        ax.set_xticks([0.13, 0.30, 0.47, 0.58, 0.67])
        ax.set_xlabel("Mean change in channel SD units", fontsize=11, color=SUBTLE, labelpad=10)
        if key == "hot_fraction":
            ax.set_yticks([10, 11, 12, 13, 14], labels=[f"{t}%" for t in (10, 11, 12, 13, 14)])
            ax.set_ylim(9.6, 14.7)
        if key == "correlation":
            ax.set_ylim(-0.52, 0.04)
        if key == "residual":
            ax.set_ylim(0.86, 1.34)
    fig.legend(
        handles=handles,
        ncols=4,
        frameon=False,
        bbox_to_anchor=(0.05, 0.74),
        loc="lower left",
        labelcolor=INK,
        fontsize=11,
    )
    fig.text(
        0.055,
        0.088,
        "The HR residual is the difference from the bilinearly enlarged low-resolution code. The last panel selects locations by clean residual energy.",
        color=SUBTLE,
        fontsize=11,
    )
    save(fig, "latent-edits.png")


def curve(name: str, minute: int) -> dict:
    if not minute:
        return read(ROOT / "trajectory" / f"{START}_60.json")
    return read(ROOT / "trajectory" / f"{name}_{minute}.json")


def quality(name: str, minute: int) -> float:
    if not minute:
        path = PRIOR / "generation" / "05min" / START
    elif minute == 60:
        path = ROOT / "generation" / name
    else:
        path = ROOT / "trajectory" / f"dit_{name}_{minute}"
    return read(path / "metrics.json")["fid"]


def trajectory() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    fig.subplots_adjust(left=0.091, right=0.961, top=0.735, bottom=0.145, wspace=0.20, hspace=0.43)
    heading(
        fig,
        "Where gradual unfreezing changes reconstruction and generation",
        "A–C   24 full-size 4KLSDB photographs in CPU FP32      /      D   3,925 Imagenette generations with identical 0133 DiT codes",
    )
    minutes = (0, 20, 40, 60)
    panels = (
        ("paired", "A    Reconstruction with each current encoder  ·  dB ↑"),
        ("fixed", "B    Reconstruction with original 0133 codes  ·  dB ↑"),
        ("drift", "C    Encoder drift  ·  % of a channel SD"),
        ("fid", "D    Fixed DiT generation  ·  FID ↓"),
    )
    for i, (ax, (key, title)) in enumerate(zip(axes.flat, panels, strict=True)):
        style(ax, title)
        for boundary in (20, 40):
            ax.axvline(boundary, color="#bdcbd7", ls="--", lw=1, zorder=0)
        for n, name in enumerate(TRIALS):
            values = []
            for t in minutes:
                row = curve(name, t)
                value = (
                    quality(name, t)
                    if key == "fid"
                    else row["drift"]["rms"] * 100
                    if key == "drift"
                    else row["summary"][key]
                )
                values.append(value)
            ax.plot(minutes, values, marker=MARKS[n], lw=2.3, color=COLORS[n], label=ARMS[n], ms=7)
        ax.set_xticks(minutes, labels=["0141 start", "20 min", "40 min", "60 min"])
        ax.ticklabel_format(style="plain", useOffset=False, axis="y")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncols=4,
        loc="lower left",
        bbox_to_anchor=(0.05, 0.778),
        frameon=False,
        fontsize=12,
        labelcolor=INK,
    )
    fig.text(
        0.055,
        0.048,
        "0144 stays frozen. The other three unlock the final encoder blocks at 20 minutes and the entire encoder at 40 minutes.",
        fontsize=11,
        color=SUBTLE,
    )
    save(fig, "training.png")


def matrix() -> None:
    data = read(ROOT / "matrix" / "summary.json")
    decoders = (BASE, START, *TRIALS)
    encoders = (BASE, *TRIALS[1:])
    fig, ax = plt.subplots(figsize=(13.8, 7.4))
    fig.subplots_adjust(left=0.176, right=0.955, top=0.65, bottom=0.217)
    heading(
        fig,
        "Which part changes generation quality?",
        "Each row uses one trained DiT. Each column decodes the exact same 3,925 samples from that row. Lower Imagenette FID is better.",
    )
    grid = np.array([[data[e]["rows"][d]["fid"] for d in decoders] for e in encoders])
    ax.imshow(grid, cmap="YlGnBu_r", aspect="auto", interpolation="nearest")
    ax.set_xticks(
        np.arange(len(decoders)),
        labels=(
            "0133\nOriginal",
            "0141\nStart",
            "0144\nFrozen",
            "0145\nGradual",
            "0146\nGaussian",
            "0147\nDenoised",
        ),
    )
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(encoders)), labels=[n + " DiT" for n in encoders])
    ax.tick_params(colors=INK, length=0, pad=10, labelsize=12)
    ax.set_xticks(np.arange(len(decoders) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(encoders) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=3)
    ax.tick_params(which="minor", length=0)
    for frame in ax.spines.values():
        frame.set_visible(False)
    for row, e in enumerate(encoders):
        for col, d in enumerate(decoders):
            ratio = (grid[row, col] - grid.min()) / (grid.max() - grid.min())
            paired = e == d or (e == BASE and d in (START, "0144"))
            ax.text(
                col,
                row,
                f"{grid[row, col]:.2f}",
                fontsize=15,
                weight="bold" if paired else "normal",
                color="white" if ratio < 0.47 else INK,
                va="center",
                ha="center",
            )
            if paired:
                ax.add_patch(
                    Rectangle(
                        (col - 0.466, row - 0.43),
                        0.932,
                        0.86,
                        fill=False,
                        edgecolor="#ef884e",
                        lw=2.8,
                    )
                )
    fig.text(
        0.055,
        0.112,
        "Outlined cells pair a decoder with the encoder used to train its DiT. The 0133, 0141 and 0144 encoders are identical.",
        fontsize=11.4,
        color=INK,
    )
    fig.text(
        0.055,
        0.059,
        "Four 21.925M DiTs, 15,136 updates each, EMA weights, 24 Euler steps, no guidance or HFF. Each decoder uses raw latent coordinates.",
        fontsize=10.6,
        color=SUBTLE,
    )
    save(fig, "generation-matrix.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["structure", "training", "matrix", "all"])
    command = parser.parse_args().task
    if command in ("structure", "all"):
        structure()
    if command in ("training", "all"):
        trajectory()
    if command in ("matrix", "all"):
        matrix()
