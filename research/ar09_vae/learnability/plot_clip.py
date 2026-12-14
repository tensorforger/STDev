"""Show the paired Inception and CLIP evaluations of the final generation checkpoint."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DISPLAY, IMAGES, MINUTES, RESULTS, SAMPLES, SEED, VAE_NAMES
from metrics import REFERENCE
from plot import BACKGROUND, COLORS, INK, SUBTLE


def read() -> tuple[list[dict], dict]:
    clip = json.loads((RESULTS / "clip_large_14.json").read_text())["results"]
    control = json.loads(REFERENCE.read_text())
    reference = dict(
        fid=control["real_train_to_validation_fid"],
        fd_clip=clip["train"]["fd_clip"],
        class_accuracy=control["validation_accuracy"] * 100,
        accuracy=clip["real"]["accuracy"] * 100,
    )
    rows = []
    for name in VAE_NAMES:
        run = json.loads((RESULTS / name / "metrics.json").read_text())
        record = run["points"][-1]
        assert record["minute"] == MINUTES[-1] and record["samples"] == SAMPLES
        assert run["seed"] == SEED and run["euler_steps"] == 24
        rows.append(
            dict(
                name=name,
                steps=record["steps"],
                fid=record["fid"],
                fd_clip=clip[name]["fd_clip"],
                class_accuracy=record["class_accuracy"] * 100,
                accuracy=clip[name]["accuracy"] * 100,
            )
        )
    assert len({row["steps"] for row in rows}) == 1
    return rows, reference


def draw(rows: list[dict], reference: dict) -> None:
    fig = plt.figure(figsize=(14, 7.4), dpi=140, facecolor=BACKGROUND)
    fig.text(
        0.048,
        0.913,
        "How do Inception and CLIP rate the same generations?",
        color=INK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.048,
        0.852,
        f"Imagenette 128 × 128    /    {SAMPLES:,} generations per VAE    /    {MINUTES[-1]} minutes, {rows[0]['steps']:,} DiT updates    /    seed {SEED}",
        color=SUBTLE,
        fontsize=12,
    )
    columns = [
        ("fid", "Inception FID   ↓"),
        ("fd_clip", "CLIP distance   ↓"),
        ("class_accuracy", "Inception class %   ↑"),
        ("accuracy", "CLIP class %   ↑"),
    ]
    grid = fig.add_gridspec(1, 4, top=0.705, bottom=0.235, left=0.164, right=0.966, wspace=0.22)
    for position, (key, title) in enumerate(columns):
        axis = fig.add_subplot(grid[0, position])
        axis.set_facecolor("white")
        axis.set_title(title, loc="left", fontsize=13.2, pad=14, weight="bold", color=INK)
        axis.set_ylim(-0.65, 3.65)
        axis.invert_yaxis()
        axis.set_yticks(
            range(4),
            [DISPLAY[r["name"]] if position == 0 else "" for r in rows],
            fontsize=12,
            weight="bold",
        )
        vals = np.array([row[key] for row in rows])
        width = max(float(np.ptp(vals)), 2.0)
        lower = max(0.0, float(vals.min()) - 0.18 * width)
        upper = float(vals.max()) + 0.65 * width
        axis.set_xlim(lower, upper)
        axis.tick_params(axis="both", length=0, pad=8, colors=SUBTLE)
        axis.locator_params(axis="x", nbins=4)
        axis.grid(axis="x", color="#E4EBF3", linewidth=0.8)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_color("#D7E1EC")
        for index, (row, color) in enumerate(zip(rows, COLORS, strict=True)):
            value = row[key]
            if position == 0:
                axis.get_yticklabels()[index].set_color(color)
            axis.scatter(value, index, color=color, s=95, edgecolor="white", linewidth=1, zorder=3)
            axis.annotate(
                f"{value:.2f}",
                (value, index),
                xytext=(10, 0),
                textcoords="offset points",
                va="center",
                color=color,
                fontsize=11.2,
                weight="bold",
            )
        description = "Real samples" if position < 2 else "Real validation"
        axis.text(
            0,
            -0.175,
            f"{description}   {reference[key]:.2f}",
            color=SUBTLE,
            fontsize=10.4,
            transform=axis.transAxes,
        )
    fig.text(
        0.048,
        0.065,
        "Distances compare generated and held-out images in each feature space. The two distances have different scales. Real baselines use class-matched training images.",
        fontsize=10.1,
        color=SUBTLE,
    )
    fig.text(
        0.048,
        0.029,
        "Classification uses nearest training centers in Inception or ten fixed text prompts in CLIP ViT-L/14. All generators use EMA, 24 uniform Euler steps and no guidance.",
        fontsize=10.1,
        color=SUBTLE,
    )
    path = IMAGES / "dit-clip.png"
    fig.savefig(path)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    draw(*read())
