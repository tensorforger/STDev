"""Plot measured reconstruction and generation as the transmitted opacity width changes."""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator

sys.path.insert(0, str(Path(__file__).parent))
from compare import BACKGROUND, DESTINATION, INK, MUTED
from summary import EXPERIMENTS, describe

SERIES = {
    "direct": ("Directly narrowed", "#82e1cb", "o", ("0032", "0031", "0030", "0029")),
    "linear": ("Linear maps", "#ffb962", "s", ("0038", "0037")),
    "nonlinear": ("Nonlinear maps", "#c5a2ff", "D", ("0040", "0039")),
    "small": ("Small side network", "#79b7ff", "^", ("0024", "0015", "0025", "0026", "0027")),
}
PANELS = (
    (
        "Reconstruction   /   thin text",
        "Text Dice at 50% coverage  ↑",
        "strokes_text_128_all_thin_dice",
        3,
    ),
    (
        "Reconstruction   /   composites",
        "Patch FID on 1,024 held-out layers  ↓",
        "composite_fid",
        2,
    ),
    ("Generation   /   layers", "Composite FID at 15,136 updates  ↓", "layers", 2),
    ("Generation   /   opaque photos", "RGB FID at 15,136 updates  ↓", "photo", 2),
)


def data(name: str, seed: int) -> dict:
    row, records = describe(name)
    out = {"width": row["channels"] - 32}
    for _, _, key, _ in PANELS:
        if key in ("layers", "photo"):
            chosen = next(
                (
                    x
                    for x in records
                    if x["run"] == name
                    and x["task"] == key
                    and x["checkpoint"] == "matched"
                    and x["seed"] == seed
                ),
                None,
            )
            if chosen:
                assert chosen["steps"] == 15136
                out[key] = chosen["generated_fid"]
                out[key + "_draw"] = chosen["draw"]
                out[key + "_trunk"] = chosen["trunk"]
        else:
            out[key] = row[key]
    return out


def draw(groups: list[str], tag: str, seed: int) -> None:
    selected = {k: SERIES[k] for k in groups}
    keys = [
        key
        for *_, names in selected.values()
        for key in names
        if (EXPERIMENTS / ("run_" + key) / "benchmark" / "metrics.json").exists()
    ]
    records = {name: data(name, seed) for name in ["ming", "0028", *keys]}
    for task in ("layers", "photo"):
        for suffix in ("_draw", "_trunk"):
            assert len({x[task + suffix] for x in records.values() if task in x}) <= 1
    widths = sorted({v["width"] for k, v in records.items() if k != "ming"})
    colors = dict(figure=BACKGROUND, panel="#192b3c", grid="#355168")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)
    fig.patch.set_facecolor(colors["figure"])
    fig.subplots_adjust(left=0.067, right=0.96, top=0.81, bottom=0.15, wspace=0.19, hspace=0.41)
    fig.text(
        0.05,
        0.935,
        "AR10    /    How much space does opacity need?",
        fontsize=23,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.05,
        0.892,
        "Fixed 32-channel RGB VAE   ·   Each point adds the indicated number of opacity channels   ·   30 minutes per tuned VAE",
        fontsize=13.1,
        color=MUTED,
    )
    for position, (axis, (title, measure, key, precision)) in enumerate(
        zip(axes.ravel(), PANELS, strict=True)
    ):
        axis.set_facecolor(colors["panel"])
        axis.tick_params(axis="both", colors=MUTED, length=0, labelsize=11, pad=8)
        axis.grid(axis="y", color=colors["grid"], linewidth=0.75)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.set_title(title, color=INK, fontweight="bold", fontsize=14, loc="left", pad=28)
        axis.text(0, 1.04, measure, transform=axis.transAxes, color=MUTED, fontsize=11.5)
        axis.set_xscale("log", base=2)
        axis.set_xlim(min(widths) / 1.20, max(widths) * 1.20)
        axis.xaxis.set_major_locator(FixedLocator(widths))
        axis.xaxis.set_major_formatter(FixedFormatter([str(x) for x in widths]))
        axis.minorticks_off()
        if position > 1:
            axis.set_xlabel("Extra opacity channels", color=MUTED, fontsize=11, labelpad=9)
        for group, (label, color, marker, names) in selected.items():
            samples = [
                (records[n]["width"], records[n][key])
                for n in names
                if n in records and key in records[n]
            ]
            if not samples:
                continue
            x, y = zip(*samples, strict=True)
            axis.plot(x, y, marker=marker, ms=8, lw=2.3, color=color, label=label, zorder=4)
            if len(groups) == 1:
                for i, (width, value) in enumerate(samples):
                    axis.annotate(
                        f"{value:.{precision}f}",
                        (width, value),
                        xytext=(-12 if position > 1 and width == 16 else 0, 10),
                        bbox=dict(
                            boxstyle="round,pad=.07", edgecolor="none", facecolor=colors["panel"]
                        ),
                        zorder=8,
                        textcoords="offset points",
                        ha="center",
                        color=color,
                        fontsize=11,
                        fontweight="bold",
                    )
        if key in records["0028"]:
            axis.scatter(
                [32],
                [records["0028"][key]],
                marker="X",
                s=127,
                zorder=5,
                color="#ff8c92",
                label="Untuned pair",
            )
        if key in records["ming"]:
            axis.axhline(
                records["ming"][key],
                lw=1.6,
                color="#becbda",
                ls=(0, (4, 4)),
                label="Ming, 16 shared",
            )
        axis.margins(y=0.20)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncols=len(handles),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.047),
        frameon=False,
        labelcolor=INK,
        fontsize=11.8,
    )
    fig.text(
        0.05,
        0.027,
        f"Raw bf16 VAE means   ·   DiT EMA, 128², 24 Euler steps, seed {seed}, no guidance or HFF   ·   For nearby points, compare more seeds.",
        color=MUTED,
        fontsize=11.3,
    )
    DESTINATION.mkdir(exist_ok=True, parents=True)
    fig.savefig(DESTINATION / f"{tag}.png", facecolor=BACKGROUND)
    plt.close(fig)
    content = {
        name: {k: v for k, v in record.items() if not k.endswith(("_draw", "_trunk"))}
        for name, record in records.items()
    }
    content["ming"]["width"] = None
    (DESTINATION / f"{tag}.json").write_text(json.dumps(content, allow_nan=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=list(SERIES), default=["direct"])
    parser.add_argument("--tag", default="width")
    parser.add_argument("--seed", type=int, default=910)
    args = parser.parse_args()
    assert re.fullmatch(r"[a-z0-9_-]+", args.tag)
    draw(args.groups, args.tag, args.seed)


if __name__ == "__main__":
    main()
