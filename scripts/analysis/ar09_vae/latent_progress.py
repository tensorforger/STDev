"""Compare intermediate VAE representations on the small CPU subsets from latent_curve."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from generation import IMAGE, INK, MUTED, PAPER
from latent_curve import OUTPUT, REFERENCES

COLORS = ("#2165AC", "#BB4A25", "#008370", "#854A9C")
PLOTS = (
    ("accuracy", "Imagenette accuracy (%)", 100),
    ("psnr", "Reconstruction PSNR (dB)", 1),
    ("noise_psnr", "Noise response PSNR (dB)", 1),
    ("posterior", "Posterior std / channel std (%)", 100),
    ("boundary", "8 px boundary / interior gradient", 1),
    ("phase", "8 px gradient spread (max / min)", 1),
)


def collect(names: list[str], minutes: list[int]) -> dict[str, list[dict]]:
    """Require the same images and category splits for every checkpoint."""
    data = {}
    comparison = None
    for name in [*REFERENCES, *names]:
        data[name] = []
        for minute in [0] if name in REFERENCES else minutes:
            row = json.loads((OUTPUT / name / f"{minute:03d}.json").read_text())
            assert row["name"] == name and row["minute"] == minute
            indices = [row[key] for key in ("photos", "train_rows", "validation_rows")]
            if comparison is None:
                comparison = indices
            assert comparison == indices
            assert [len(v) for v in indices] == [16, 1280, 960]
            assert np.isfinite([row[key] for key, _, _ in PLOTS]).all()
            data[name].append(row)
    return data


def compare(name: str, a: dict, b: dict) -> None:
    """Show paired PSNR change and number of changed class predictions."""
    delta = np.subtract(b["psnr_images"], a["psnr_images"])
    print(
        name,
        a["minute"],
        b["minute"],
        "PSNR change",
        round(delta.mean(), 4),
        "SE",
        round(delta.std(ddof=1) / np.sqrt(len(delta)), 4),
        "accuracy change (pp)",
        round((b["accuracy"] - a["accuracy"]) * 100, 2),
        "changed predictions",
        np.count_nonzero(np.subtract(b["predictions"], a["predictions"])),
        "of",
        len(b["predictions"]),
    )


def chart(data: dict[str, list[dict]], labels: list[str], path: Path) -> None:
    names = [name for name in data if name not in REFERENCES]
    assert 1 <= len(names) <= len(COLORS) and len(labels) == len(names)
    minutes = [row["minute"] for row in data[names[0]]]
    figure, panels = plt.subplots(2, 3, figsize=(16, 9.2), dpi=135, facecolor=PAPER)
    figure.subplots_adjust(
        left=0.067, right=0.965, top=0.76, bottom=0.18, hspace=0.42, wspace=0.246
    )
    figure.text(
        0.055,
        0.924,
        "How do the latents change over training?",
        weight="bold",
        color=INK,
        fontsize=22,
    )
    figure.text(
        0.055,
        0.875,
        "CPU float32   /   Posterior means   /   1,280 train and 960 validation images for the class probe   /   16 fixed 4KLSDB crops for all other panels",
        color=MUTED,
        fontsize=12,
    )
    for axis, (key, title, scale) in zip(panels.flat, PLOTS, strict=True):
        axis.set_title(title, fontsize=13.2, color=INK, loc="left", weight="bold", pad=10)
        axis.grid(axis="y", color="#E4EAF0")
        for spine in axis.spines.values():
            spine.set_color("#D6E1EB")
        axis.set_xticks(minutes, [f"{m} min" for m in minutes])
        axis.tick_params(length=0, pad=7, colors=MUTED)
        axis.margins(x=0.085, y=0.13)
        if key == "posterior":
            axis.set_yscale("log")
            axis.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:g}"))
            axis.tick_params(which="minor", length=0)
        for name, label, style in zip(REFERENCES, ("FLUX.2", "KVAE"), ("--", ":"), strict=True):
            axis.axhline(scale * data[name][0][key], color="#5B6473", lw=1.6, ls=style, label=label)
        for i, name in enumerate(names):
            axis.plot(
                minutes,
                [scale * row[key] for row in data[name]],
                label=f"{name}   {labels[i]}",
                color=COLORS[i],
                marker="osD^"[i],
                lw=2.3,
                ms=7.6,
                mec="white",
                mew=0.9,
            )
    handles, legend = panels[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend,
        loc="center",
        bbox_to_anchor=(0.5, 0.827),
        ncol=len(legend),
        frameon=False,
        labelcolor=INK,
        fontsize=11,
        columnspacing=1.6,
    )
    figure.text(
        0.055,
        0.084,
        "Noise response compares each clean reconstruction with its decode after adding 10% of each channel’s standard deviation as Gaussian noise.",
        color=INK,
        fontsize=11.6,
    )
    figure.text(
        0.055,
        0.047,
        "The class probe uses the mean and standard deviation of each latent channel. These subset scores are separate from Axis 1k and the generation tests.",
        color=MUTED,
        fontsize=10.9,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--minutes", type=int, nargs="+", default=[30, 60, 90, 120])
    args = parser.parse_args()
    assert sorted(set(args.minutes)) == args.minutes
    data = collect(args.names, args.minutes)
    if len(args.minutes) > 1:
        for name in args.names:
            compare(name, data[name][0], data[name][-1])
    path = IMAGE / "curves" / ("latents-" + "-".join(args.names) + ".png")
    chart(data, args.labels, path)


if __name__ == "__main__":
    main()
