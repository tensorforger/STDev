"""Show the complementarity of two channel sets and student recovery versus generation FID."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from generation import IMAGE, INK, MUTED, PAPER, ROOT, STYLES


def chart(minutes: int) -> None:
    probe = json.loads((ROOT / "teacher_subspace.json").read_text())["results"]
    classes = {row["channels"]: row["accuracy"] for row in probe if row["basis"] == "pixels"}
    context = json.loads((ROOT / "subspace_context.json").read_text())["results"]
    with (ROOT / f"subspace_transfer_{minutes}min.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    figure = plt.figure(figsize=(16.6, 9.2), dpi=140, facecolor=PAPER)
    figure.text(
        0.048,
        0.928,
        "Two sets of channels in the KVAE teacher",
        weight="bold",
        color=INK,
        fontsize=23,
    )
    figure.text(
        0.048,
        0.875,
        "Whiten the 32 channels and order them by how well a linear map from the local 8×8 RGB tile predicts them. Fit on 128 crops from 4KLSDB.",
        color=MUTED,
        fontsize=12.4,
    )
    left = figure.add_axes((0.106, 0.265, 0.297, 0.46))
    right = figure.add_axes((0.508, 0.265, 0.452, 0.46))
    for axes in (left, right):
        axes.tick_params(colors=INK, length=0, pad=8, labelsize=10.8)
        axes.set_axisbelow(True)
        for spine in axes.spines.values():
            spine.set_color("#D9E3EC")
    for x, title, caption in [
        (0.046, "What can each half predict?", "Linear probes on the frozen KVAE"),
        (
            0.47,
            "How well do other VAEs recover the last 16?",
            f"{minutes} min VAEs   /   Matched short DiT test   /   Lower FID is better",
        ),
    ]:
        figure.text(x, 0.791, title, color=INK, weight="bold", fontsize=16)
        figure.text(x, 0.751, caption, color=MUTED, fontsize=11.4)
    left.set_xlim(0, 100)
    left.set_ylim(-0.54, 2.54)
    left.set_yticks([2, 1, 0], ["All 32", "First 16", "Last 16"])
    left.grid(axis="x", color="#E1E9F0")
    a = [100 * classes[width] for width in (32, 16, -16)]
    b = [100 * context[f"{name}_3"]["detail"]["reduction"] for name in ("all", "first16", "last16")]
    for label, series, offset, color in [
        ("Class accuracy (%)", a, 0.158, "#1C628B"),
        ("Detail error reduction (%)", b, -0.158, "#CE633D"),
    ]:
        positions = np.array([2, 1, 0]) + offset
        left.barh(positions, series, 0.25, color=color, label=label)
        for value, pos in zip(series, positions, strict=True):
            left.text(
                value + 1.3,
                pos,
                f"{value:.1f}",
                va="center",
                color=color,
                fontsize=10.7,
                weight="bold",
            )
    left.legend(
        ncol=1,
        bbox_to_anchor=(0.5, -0.068),
        loc="upper center",
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    right.set_xlabel(
        "R² for predicting the last 16 KVAE directions", fontsize=11.4, color=INK, labelpad=6
    )
    right.set_ylabel("Imagenette generation FID", fontsize=11.4, color=INK, labelpad=7)
    right.grid(color="#E1E9F0")
    for name in (
        "From scratch",
        "Local FLUX.2",
        "Local KVAE",
        "FLUX.2 + WiT",
        "FLUX.2 full reference",
        "KVAE-2D-3.0",
    ):
        members = [r for r in rows if r["family"] == name]
        if not members:
            continue
        color, marker = STYLES[name]
        official = name in ("FLUX.2 full reference", "KVAE-2D-3.0")
        right.scatter(
            [float(r["last16"]) for r in members],
            [float(r["generation"]) for r in members],
            c=color,
            marker=marker,
            s=90 if official else 52,
            alpha=0.93,
            edgecolor="white",
            linewidths=0.7,
            label=name.replace(" full reference", " full").replace("KVAE-2D-3.0", "KVAE 3.0"),
        )
    right.legend(
        ncol=3,
        bbox_to_anchor=(0.48, -0.153),
        loc="upper center",
        frameon=False,
        labelcolor=INK,
        fontsize=10.1,
        handletextpad=0.35,
        columnspacing=1.2,
    )
    right.set_xlim(-0.04, 1.05)
    right.margins(y=0.14)
    offsets = {
        "0123": (10, 6),
        "0127": (10, 6),
        "0124": (7, 6),
        "0089": (8, 8),
        "0128": (8, 6),
        "0129": (-35, 4),
        "0130": (8, 6),
        "0131": (-35, 7),
        "0132": (6, -13),
        "0133": (8, 6),
        "0134": (8, 6),
        "0135": (8, 6),
    }
    for name, shift in offsets.items():
        for row in rows:
            if row["name"] == name:
                right.annotate(
                    name,
                    (float(row["last16"]), float(row["generation"])),
                    xytext=shift,
                    textcoords="offset points",
                    color=INK,
                    fontsize=10.8,
                    weight="bold",
                )
    figure.text(
        0.046,
        0.075,
        "Class accuracy uses Imagenette channel means and covariances. Detail measures 3×3 latent neighborhoods predicting RGB variation within each 8×8 tile on 32 new crops.",
        color=INK,
        fontsize=10.8,
    )
    figure.text(
        0.046,
        0.039,
        "The right panel fits a pointwise map on training images and scores it on validation images. Each dot uses one VAE. DiT FID uses 3,925 generations after 15,136 updates.",
        color=MUTED,
        fontsize=10.8,
    )
    path = IMAGE / f"kvae-directions-{minutes}min.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=int, default=30, choices=(30, 120))
    chart(parser.parse_args().minutes)
