"""Plot a validated run history with its AR9 or AR10 reference and decay window."""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
from matplotlib.ticker import MaxNLocator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from stdev.training.run_paths import training_run_paths

INK = "#143148"
MUTED = "#456179"
TEAL = "#006D74"
CORAL = "#B34828"
GRID = "#D6E4E9"
SOFT = "#E8F4F2"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    paths = training_run_paths(args.run_name)
    audit = json.loads((paths.root / "audit.json").read_text())
    progress = json.loads((paths.root / "progress.json").read_text())
    config = audit["state"]["config"]
    stage = config["stage"]
    with (paths.root / "evaluation_history.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    raw = sorted((row for row in rows if row["weights"] == "raw"), key=lambda row: int(row["step"]))
    averaged = [row for row in rows if row["weights"] == "ema"]
    if not raw or int(raw[-1]["step"]) != audit["step"]:
        raise ValueError("Audit and evaluation history differ")
    reader = EventAccumulator(str(paths.tensorboard), size_guidance={"scalars": 0}).Reload()
    elapsed = {item.step: item.value / 60 for item in reader.Scalars("train/elapsed")}
    rates = {
        item.step: item.value for item in reader.Scalars("train/lr") if item.step <= audit["step"]
    }
    baseline = audit["reference_scalars"]
    minutes = [float(row["elapsed_seconds"]) / 60 for row in raw]
    labels = {
        "rgb": ("RGB teacher", "AR9 0133", "0133", "patch_fid", "psnr"),
        "alpha": ("Opacity teacher", "AR10 0042", "0042", "composite_patch_fid", "edge_mae"),
        "joint": (
            f"Joint decoder · {config.get('preset', '')}",
            "AR9 / AR10",
            "0133",
            "patch_fid",
            "composite_patch_fid",
        ),
    }
    names = {
        "patch_fid": "RGB patch FID",
        "composite_patch_fid": "Native composite FID",
        "psnr": "RGB PSNR (dB)",
        "edge_mae": "Edge opacity MAE",
    }
    title, reference, identifier, primary, secondary = labels[stage]
    figure = pyplot.figure(figsize=(11.2, 6.2), facecolor="white")
    layout = figure.add_gridspec(
        2,
        2,
        left=0.090,
        right=0.969,
        bottom=0.158,
        top=0.771,
        hspace=0.66,
        wspace=0.31,
        height_ratios=[3, 1],
    )
    axes = [figure.add_subplot(layout[0, column]) for column in range(2)]
    learning = figure.add_subplot(layout[1, :])
    for axis in (*axes, learning):
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.tick_params(axis="both", colors=MUTED, length=0, labelsize=9, pad=6)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        axis.set_xlim(0, max(minutes) * 1.045)
        decay = progress["decay_start"]
        if config.get("training_budget"):
            declining = [
                elapsed[step]
                for step, rate in rates.items()
                if step > 400 and rate < max(rates.values()) * 0.99999
            ]
            if declining:
                decay = min(declining) * 60
        if decay is not None:
            axis.axvspan(decay / 60, max(minutes) * 1.045, facecolor=SOFT, zorder=-2)
    for axis, key in zip(axes, (primary, secondary), strict=True):
        values = [float(row[key]) for row in raw]
        axis.plot(minutes, values, color=TEAL, marker="o", markersize=4, linewidth=2, label="Raw")
        if averaged:
            axis.scatter(
                [float(row["elapsed_seconds"]) / 60 for row in averaged],
                [float(row[key]) for row in averaged],
                marker="D",
                s=40,
                color=CORAL,
                edgecolors="white",
                linewidths=0.8,
                zorder=4,
                label="Final EMA",
            )
        source = "0042" if key == "composite_patch_fid" else identifier
        archived = baseline.get(f"reference/{source}/{key}")
        if archived is not None:
            axis.axhline(
                archived,
                color=MUTED,
                linestyle=(0, (4, 3)),
                linewidth=1.2,
                label=f"{source}   {archived:.4f}",
            )
        axis.set_title(names[key], loc="left", color=INK, fontsize=12, weight="bold", pad=12)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.margins(y=0.18)
        axis.legend(frameon=False, loc="best", ncols=1, fontsize=8, labelcolor=INK)
    learning.plot(
        [elapsed[step] for step in rates],
        [rate / max(rates.values()) for rate in rates.values()],
        color=TEAL,
        linewidth=1.75,
    )
    learning.set_title(
        "Learning rate as a share of peak", loc="left", fontsize=10, color=INK, pad=7
    )
    learning.set_ylim(-0.04, 1.08)
    learning.set_yticks([0, 0.5, 1], labels=["0%", "50%", "100%"])
    learning.set_xlabel("Elapsed minutes including validation", color=MUTED, fontsize=9, labelpad=7)
    figure.text(0.054, 0.921, title, color=INK, weight="bold", fontsize=20)
    figure.text(
        0.055,
        0.864,
        f"{args.run_name}     /     {audit['step']:,} updates     /     {len(raw)} checks     /     reference {reference}",
        color=MUTED,
        fontsize=10,
    )
    setting = {
        "rgb": "Axis v1 1k · 1,000 images · 16,000 patches",
        "alpha": "AR10 · 1,024 held-out native layers · 8,192 composites",
        "joint": "Axis v1 1k and AR10 native layers",
    }[stage]
    figure.text(
        0.055,
        0.028,
        f"{setting}     /     bf16 posterior means     /     HFF off",
        color=MUTED,
        fontsize=9,
    )
    target = paths.root / "evaluation_history.png"
    figure.savefig(target, dpi=150)
    pyplot.close(figure)
    print(target)


if __name__ == "__main__":
    main()
