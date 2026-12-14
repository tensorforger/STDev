"""Measure agreement between single-VAE screens and matched short DiT learning."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
from generation import IMAGE, INK, MUTED, PAPER, ROOT, STYLES, group

CHECKS = {
    "shift_1": "One-pixel shift RMS",
    "edge_energy": "Edge energy fraction",
    "incremental_shift_r2": "Gradient fit gain",
    "gray_rms": "Uniform gray RMS",
    "channel_10_db": "Noise PSNR",
    "posterior_relative_median": "Posterior width",
    "linear_r2": "Linear 2× R²",
    "whitened_r2": "Whitened 2× R²",
    "dit_adjacent": "Adjacent correlation",
    "dino_similarity_correlation": "DINO agreement",
    "imagenette_ridge": "Ridge accuracy",
    "patch_fid": "Roundtrip patch_fid",
}
TARGET = "dit_fid_5min"


def scores(rows: list[dict], key: str) -> np.ndarray:
    return np.array([float(row[key]) for row in rows], dtype=np.float64)


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def paired(rows: list[dict], key: str) -> dict:
    """Compare two scalar rankings, retaining ties and the count of informative model pairs."""
    signal, target = scores(rows, key), scores(rows, TARGET)
    a, b = np.triu_indices(len(rows), k=1)
    keep = np.abs(target[a] - target[b]) >= 5
    direction = np.sign((target[a] - target[b]) * (signal[a] - signal[b]))
    return dict(
        spearman=rank_correlation(signal, target),
        pairs=int(keep.sum()),
        concordant=int((direction[keep] > 0).sum()),
        discordant=int((direction[keep] < 0).sum()),
    )


def compare(rows: list[dict]) -> dict:
    return dict(
        names=[row["name"] for row in rows],
        measures={key: paired(rows, key) for key in CHECKS},
    )


def draw(rows: list[dict], local: list[dict], later: list[dict], destination: Path) -> None:
    fig = plt.figure(figsize=(14, 7.6), dpi=145, facecolor=PAPER)
    fig.text(
        0.055,
        0.924,
        "Which VAE checks track early generation quality?",
        fontsize=21,
        color=INK,
        weight="bold",
    )
    caption = f"Imagenette 128²    /    15,136 updates of a 22M DiT    /    {len(rows)} models through run 0075"
    if later:
        caption += f"    /    {len(later)} later models in outlined circles"
    fig.text(0.055, 0.872, caption, fontsize=11, color=MUTED)
    grid = fig.add_gridspec(
        1,
        3,
        left=0.07,
        right=0.97,
        top=0.74,
        bottom=0.19,
        wspace=0.22,
        width_ratios=(1.03, 1.03, 1),
    )
    original = set(row["name"] for row in rows)
    together = rows + later
    lower = min(100, np.floor(min(scores(together, TARGET)) / 10) * 10 - 5)
    upper = max(211, np.ceil(max(scores(together, TARGET)) / 10) * 10 + 3)
    for index, (key, title, label, factor) in enumerate(
        (
            ("shift_1", "Encoder sensitivity", "Code RMS after a 1 px shift", 1),
            ("edge_energy", "Decoder noise response", "Error energy near edges (%)", 100),
        )
    ):
        ax = fig.add_subplot(grid[0, index])
        ax.set_title(title, fontsize=14, color=INK, weight="bold", loc="left", pad=12)
        ax.set_facecolor("white")
        ax.set_axisbelow(True)
        ax.grid(color="#e3eaf1", linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_color("#d6e0e9")
        ax.tick_params(colors=MUTED, length=0, pad=6, labelsize=9.5)
        for row in together:
            name = row["name"]
            color, marker = STYLES[group(row)]
            new = name not in original
            x, y = float(row[key]) * factor, float(row[TARGET])
            ax.scatter(
                x,
                y,
                marker="o" if new else marker,
                s=52 if new else 46,
                color="white" if new else color,
                edgecolors=color if new else "white",
                linewidths=1.6 if new else 0.7,
                zorder=4 if new else 3,
            )
            offsets = (
                {
                    "flux2": (7, -2),
                    "kvae": (7, -1),
                    "0075": (8, 4),
                    "0074": (12, 6),
                    "0022": (-7, 8),
                }
                if index == 0
                else {
                    "kvae": (-7, -3),
                    "0031": (8, -7),
                    "0057": (-8, -3),
                    "0074": (-8, 7),
                    "0075": (-8, 4),
                }
            )
            if name in offsets:
                dx, dy = offsets[name]
                ax.annotate(
                    {"flux2": "FLUX.2", "kvae": "KVAE"}.get(name, name),
                    (x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="left" if dx > 0 else "right",
                    va="center",
                    color=color,
                    weight="bold",
                    fontsize=9,
                    zorder=6,
                )
        ax.set_xlabel(label, fontsize=10, color=MUTED, labelpad=9)
        ax.set_ylim(lower, upper)
        ax.margins(x=0.09)
        if index == 0:
            ax.set_ylabel("Generation FID   ↓", fontsize=11, color=INK, labelpad=7)
    table = fig.add_subplot(grid[0, 2])
    table.axis("off")
    table.set_title(
        "Rank correlation with FID", fontsize=14, color=INK, weight="bold", loc="left", pad=12
    )
    table.text(0, 0.96, "Measure", color=INK, fontsize=10, weight="bold")
    comparison = later if len(later) >= 3 else local
    labels = ("First 35", "Later") if comparison is later else ("All", "Local F.")
    for x, label in [(0.73, labels[0]), (0.99, labels[1])]:
        table.text(x, 0.96, label, color=INK, fontsize=10, ha="right", weight="bold")
    for i, (key, label) in enumerate(CHECKS.items()):
        y = 0.888 - i * 0.075
        if i % 2 == 0:
            table.add_patch(
                plt.Rectangle((-0.013, y - 0.034), 1.03, 0.07, color="white", clip_on=False)
            )
        table.text(0, y, label, color=INK, fontsize=9.6, va="center")
        for x, data in [(0.73, rows), (0.99, comparison)]:
            rho = rank_correlation(scores(data, key), scores(data, TARGET))
            table.text(
                x,
                y,
                f"{rho:+.2f}",
                fontsize=10,
                ha="right",
                va="center",
                color="#007A69" if abs(rho) >= 0.9 else INK,
                weight="bold" if abs(rho) >= 0.9 else "normal",
            )
    handles = []
    for category, (color, marker) in STYLES.items():
        if not any(group(row) == category for row in together):
            continue
        handles.append(
            Line2D([], [], marker=marker, color=color, markersize=7, linestyle="", label=category)
        )
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="upper left",
        bbox_to_anchor=(0.045, 0.853),
        frameon=False,
        labelcolor=INK,
        fontsize=8.6 if len(handles) > 6 else 10,
        columnspacing=1.1 if len(handles) > 6 else 1.7,
    )
    note = (
        f"Later includes {len(later)} subsequent VAEs starting with 0076."
        if comparison is later
        else f"Local F. includes {len(local)} local FLUX.2 fine-tunes through 0075."
    )
    fig.text(
        0.055,
        0.074,
        note + " Negative values mean higher measurements accompany lower generation FID.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.055,
        0.035,
        "Several variants share weights and training recipes. Correlations describe this sample. The encoder test uses 16 crops and the noise test uses 24.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(destination)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, default=75)
    args = parser.parse_args()
    assert args.through >= 75
    with (ROOT / "results_30min.csv").open() as handle:
        records = [
            row for row in csv.DictReader(handle) if row[TARGET] and all(row[k] for k in CHECKS)
        ]
    initial = [row for row in records if row["name"] in {"flux2", "kvae"} or int(row["name"]) <= 75]
    later = [
        row for row in records if row["name"].isdigit() and 75 < int(row["name"]) <= args.through
    ]
    local = [row for row in initial if row["initialization"].startswith("FLUX.2")]
    assert len(initial) == 35 and len(local) == 28
    report = {"through_0075": compare(initial), "local_flux": compare(local)}
    for label, subset in [
        ("later", later),
        ("later_flux", [r for r in later if r["initialization"].startswith("FLUX.2")]),
        ("later_kvae", [r for r in later if r["initialization"].startswith("KVAE")]),
        ("later_sub1", [r for r in later if float(r["patch_fid"]) < 1.0]),
        (
            "later_scratch",
            [
                r
                for r in later
                if r["initialization"] == "random" or r["initialization"].startswith("pyramid")
            ],
        ),
        ("later_wit", [r for r in later if r["architecture"] == "Pyramid"]),
    ]:
        if len(subset) >= 3:
            report[label] = compare(subset)
    stem = f"dit-predictors-{args.through:04d}"
    (ROOT / f"{stem}.json").write_text(json.dumps(report, indent=2))
    draw(initial, local, later, IMAGE / f"{stem}.png")
    print(IMAGE / f"{stem}.png")
    print("diagnostic", *report)
    for key in CHECKS:
        values = [data["measures"][key]["spearman"] for data in report.values()]
        print(key, *["—" if item is None else f"{item:+.3f}" for item in values])


if __name__ == "__main__":
    main()
