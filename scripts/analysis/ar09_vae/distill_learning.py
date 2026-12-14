"""Plot measured equal-update and equal-time checks for decoder-only training."""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import IMAGES, ROOT
from distill_panels import INK, NAMES, PAPER, TEXT
from response_controls import digest, directory, read, write_json

COLORS = ("#087961", "#d25724", "#3963ba", "#853c96", "#b5881c", "#3e4758")
STAGES = ("update_2048", "update_4096", "half", "model")


def points(name: str) -> list[dict]:
    folder = directory(name)
    record = read(folder / "train.json")
    rows = []
    for stage in STAGES:
        source = folder / "checkpoints" / stage
        item = read(ROOT / "curves" / f"{name}_{stage}.json")
        assert item["name"] == name and item["stage"] == stage and item["count"] == 32
        assert item["hash"] == digest(source.with_suffix(".pt"))
        timing = (
            read(source.with_suffix(".json"))
            if stage.startswith("update")
            else (record["snapshots"][0] if stage == "half" else record)
        )
        if stage.startswith("update"):
            assert timing["constant_lr"] and str(timing["steps"]) == stage.split("_")[1]
        scores = np.array(item["sample_psnr"])
        assert len(scores) == 32 and np.isclose(scores.mean(), item["photo_db"])
        rows.append(
            dict(
                stage=stage,
                steps=timing["steps"],
                seconds=timing["seconds"],
                photo_db=item["photo_db"],
                clean_rmse=item["clean_rmse"],
                steppe_rmse=item["steppe_rmse"],
                dit_rmse=item["dit_rmse"],
                fine_response=item["fine_response"],
            )
        )
    assert all(
        r["seconds"] < s["seconds"] and r["steps"] < s["steps"]
        for r, s in zip(rows[:-1], rows[1:], strict=True)
    )
    return rows


def compare(names: list[str], tag: str) -> None:
    assert 1 < len(names) <= len(COLORS)
    series = {n: points(n) for n in names}
    schedule = ROOT / "curves" / (tag + "_matched.json")
    write_json(schedule, series)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 7.0), dpi=128, sharey=True)
    fig.subplots_adjust(left=0.069, right=0.97, bottom=0.206, top=0.712, wspace=0.10)
    fig.set_facecolor(PAPER)
    fig.text(
        0.034,
        0.91,
        "Learning per example and per minute",
        fontsize=23,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.852,
        "32 Axis images    /    Central 256² crops    /    Same 0133 encoder    /    Reconstruction PSNR in dB    /    Higher is better",
        fontsize=12,
        color=TEXT,
    )
    entries = []
    for i, (name, rows) in enumerate(series.items()):
        entries.append(Line2D([], [], color=COLORS[i], lw=3, label=name + "   " + NAMES[name]))
        scores = [r["photo_db"] for r in rows]
        print(
            name,
            [f"{r['steps']:,} / {r['seconds'] / 60:.2f} min / {r['photo_db']:.3f}" for r in rows],
            flush=True,
        )
        for column, axis in enumerate(axes):
            key, unit = (("steps", 1000.0), ("seconds", 60.0))[column]
            xs = [r[key] / unit for r in rows]
            axis.plot(xs, scores, color=COLORS[i], linewidth=2.2, alpha=0.89)
            for x, y, marker in zip(xs, scores, ("o", "o", "s", "s"), strict=True):
                axis.scatter(
                    x,
                    y,
                    s=70,
                    marker=marker,
                    color=COLORS[i],
                    edgecolor="white",
                    linewidth=1,
                    zorder=5,
                )
    lower = min(r["photo_db"] for rows in series.values() for r in rows)
    upper = max(r["photo_db"] for rows in series.values() for r in rows)
    for i, axis in enumerate(axes):
        axis.set_axisbelow(True)
        axis.grid(axis="both", alpha=0.32, color="#aabacc")
        axis.set_xscale("log", base=2)
        ticks = ([2.048, 4.096, 8, 16, 24, 32, 40], [1.5, 3, 5, 10, 15, 20, 30])[i]
        labels = (
            ["2,048", "4,096", "8k", "16k", "24k", "32k", "40k"],
            ["1.5", "3", "5", "10", "15", "20", "30"],
        )[i]
        axis.set_xticks(ticks, labels)
        axis.set_xlim(*((1.85, 45), (1.3, 34))[i])
        axis.set_ylim(np.floor(lower - 0.5), np.ceil(upper + 0.5))
        axis.set_xlabel(
            ("Updates   ·   16 crops per step", "Elapsed minutes   ·   1 GPU per run")[i],
            color=TEXT,
            fontsize=12,
            labelpad=10,
        )
        axis.tick_params(axis="both", colors=TEXT, labelsize=11, width=0)
        axis.spines[:].set_visible(False)
    axes[0].set_ylabel("Crop PSNR (dB)", fontsize=12, color=TEXT, labelpad=10)
    fig.legend(
        handles=entries,
        loc="center",
        bbox_to_anchor=(0.50, 0.777),
        frameon=False,
        ncol=len(names) if len(names) <= 4 else 3,
        labelcolor=INK,
        fontsize=11,
        columnspacing=2.0,
    )
    fig.text(
        0.035,
        0.055,
        "Circles mark 2,048 and 4,096 updates. Squares mark 15 and 30 minutes. Lines connect checkpoints on log-scaled horizontal axes.",
        fontsize=11,
        color=TEXT,
    )
    IMAGES.mkdir(exist_ok=True, parents=True)
    fig.savefig(IMAGES / (tag + "-learning.png"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("decoders", nargs="+")
    args = parser.parse_args()
    compare(args.decoders, args.tag)
