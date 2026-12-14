"""Show both reconstruction quality and matched five-minute image generation results."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from results import diagnostics, records

INK = "#162C46"
MUTED = "#49617B"
PAPER = "#F5F8FB"
STYLES = {
    "FLUX.2 full reference": ("#233D79", "D"),
    "KVAE-2D-3.0": ("#AD3054", "P"),
    "Local KVAE": ("#C17A11", "v"),
    "Local FLUX.2": ("#007A69", "o"),
    "Random local FLUX.2": ("#794A2F", "<"),
    "FLUX.2 + WiT": ("#BC536A", "H"),
    "From scratch": ("#8A4CAF", "s"),
    "DCT research control": ("#B64F18", "X"),
    "Before fine-tuning": ("#607F91", "^"),
}
IMAGE = DEV_DIRECTORY / "ar09_vae" / "images"
ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae"


def group(row: dict) -> str:
    if row["name"] == "kvae":
        return "KVAE-2D-3.0"
    if row["name"] == "flux2":
        return "FLUX.2 full reference"
    if row["name"].startswith("initial"):
        return "Before fine-tuning"
    if row["group"] != "no DCT":
        return "DCT research control"
    if row.get("architecture") == "Hybrid":
        return "FLUX.2 + WiT"
    if row["initialization"].startswith("KVAE"):
        return "Local KVAE"
    if row["initialization"].startswith("FLUX.2"):
        return "Local FLUX.2"
    if row.get("architecture") == "LocalFlux":
        return "Random local FLUX.2"
    return "From scratch"


def values(minutes: int) -> list[dict]:
    measured = [row for row in records(minutes) if "dit_fid_5min" in row]
    for width in (4, 8, 16, 32) if minutes == 30 else ():
        name = f"initial{width}"
        point = diagnostics(name)
        path = ROOT / f"initial_window_{width}" / "metrics.json"
        if path.exists() and "dit_fid_5min" in point:
            measured.append(dict(name=name, **json.loads(path.read_text())["quality"], **point))
    for row in measured:
        row["label"] = {"flux2": "FLUX.2", "kvae": "KVAE"}.get(
            row["name"], row["name"].replace("initial", "Init ")
        )
        row["series"] = group(row)
    return sorted(measured, key=lambda row: row["dit_fid_5min"])


def select(measured: list[dict], chosen: list[str]) -> list[dict]:
    """Always include controls and a mix of the best generation and reconstruction scores."""
    assert "flux2" in {r["name"] for r in measured}
    assert set(chosen).issubset({r["name"] for r in measured})
    selected = {"flux2", *chosen}
    if not chosen:
        for style in STYLES:
            cohort = [r for r in measured if r["series"] == style]
            if cohort:
                for row in (cohort[0], min(cohort, key=lambda r: r["patch_fid"])):
                    if len(selected) < 12:
                        selected.add(row["name"])
        for reconstruction, generation in zip(
            sorted(measured, key=lambda r: r["patch_fid"]), measured, strict=True
        ):
            for row in (reconstruction, generation):
                if len(selected) < 12:
                    selected.add(row["name"])
    assert len(selected) <= 12
    return [r for r in measured if r["name"] in selected]


def frontier(cohort: list[dict]) -> list[dict]:
    """Keep local candidates for which no single competitor improves both objectives."""
    best = float("inf")
    result = []
    for row in sorted(cohort, key=lambda r: (r["patch_fid"], r["dit_fid_5min"])):
        if row["dit_fid_5min"] < best:
            best = row["dit_fid_5min"]
            result.append(row)
    return result


def representatives(boundary: list[dict], count: int) -> list[dict]:
    """Spread labels over the tradeoff curve while retaining its extremes."""
    if len(boundary) <= count:
        return boundary
    columns = ("patch_fid", "dit_fid_5min")
    spans = [abs(boundary[0][key] - boundary[-1][key]) for key in columns]
    chosen = [boundary[0], boundary[-1]]

    def separation(candidate: dict) -> float:
        return min(
            sum(
                ((other[key] - candidate[key]) / span) ** 2
                for key, span in zip(columns, spans, strict=True)
            )
            for other in chosen
        )

    while len(chosen) < count:
        candidate = max(boundary, key=separation)
        if separation(candidate) < 0.05**2:
            break
        chosen.append(candidate)
    return sorted(chosen, key=lambda row: row["patch_fid"])


def draw(
    measured: list[dict],
    selected: list[dict],
    path: Path,
    minutes: int,
    boundary: list[dict] | None = None,
    cohort_size: int | None = None,
) -> None:
    figure = plt.figure(figsize=(15, 8.2), dpi=140, facecolor=PAPER)
    figure.text(
        0.054,
        0.922,
        "Local VAEs on screened training data"
        if boundary
        else "Reconstruction and five-minute generation",
        fontsize=23,
        color=INK,
        weight="bold",
    )
    figure.text(
        0.054,
        0.873,
        f"{minutes} min VAE training    /    Axis v1 1k at 1024²    /    Imagenette at 128²    /    15,136 DiT updates    /    3,925 generations per VAE",
        color=MUTED,
        fontsize=12,
    )
    axes = figure.add_axes((0.075, 0.19, 0.455, 0.54))
    axes.set_facecolor("white")
    axes.grid(color="#E3EBF2", linewidth=1, zorder=0)
    axes.tick_params(labelsize=11, colors=MUTED, length=0, pad=7)
    for spine in axes.spines.values():
        spine.set_edgecolor("#D1DFEA")
    span = [r["patch_fid"] for r in measured]
    logarithmic = max(span) > 10 * min(span)
    if logarithmic:
        axes.set_xscale("log")
        ticks = [m * 10.0**i for i in range(-2, 4) for m in (1, 2, 5)]
        axes.set_xticks([x for x in ticks if 0.9 * min(span) <= x <= 1.1 * max(span)])
        axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axes.tick_params(axis="x", which="minor", length=0, labelbottom=False)
    title = "Roundtrip patch_fid  (log scale)   ↓" if logarithmic else "Roundtrip patch_fid   ↓"
    axes.set_xlabel(title, fontsize=12, color=INK, labelpad=11)
    axes.set_ylabel("Generation FID   ↓", fontsize=12, color=INK, labelpad=11)
    reference = next(r for r in selected if r["name"] == "flux2")
    if boundary:
        axes.step(
            [r["patch_fid"] for r in boundary],
            [r["dit_fid_5min"] for r in boundary],
            where="post",
            linewidth=1.1,
            color="#7793A6",
            zorder=2,
        )
        for row in selected:
            if row["name"] in {"flux2", "kvae"}:
                axes.axhline(
                    row["dit_fid_5min"],
                    color=STYLES[row["series"]][0],
                    dashes=(4, 4),
                    linewidth=1.2,
                )
    else:
        axes.axvline(reference["patch_fid"], color="#9BAEC1", dashes=(4, 4), linewidth=1.2)
        axes.axhline(reference["dit_fid_5min"], color="#9BAEC1", dashes=(4, 4), linewidth=1.2)
    ids = {row["name"] for row in selected}
    lines = []
    for group_name, (color, marker) in STYLES.items():
        subset = [r for r in measured if r["series"] == group_name]
        if boundary and group_name in ("FLUX.2 full reference", "KVAE-2D-3.0"):
            lines.append(Line2D([], [], dashes=(4, 4), color=color, label=group_name + " FID"))
        elif subset:
            lines.append(
                Line2D(
                    [], [], marker=marker, color=color, markersize=9, linestyle="", label=group_name
                )
            )
        for row in subset:
            active = row["name"] in ids
            axes.scatter(
                row["patch_fid"],
                row["dit_fid_5min"],
                s=102 if active else 40,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=1.0,
                alpha=1 if active else 0.34,
                zorder=4 if active else 3,
            )
    axes.margins(x=0.16, y=0.14)
    figure.legend(
        handles=lines,
        ncols=4 if len(lines) > 7 else len(lines),
        loc="upper left",
        bbox_to_anchor=(0.045, 0.858 if len(lines) > 7 else 0.837),
        labelcolor=INK,
        frameon=False,
        fontsize=11,
        handletextpad=0.45,
        columnspacing=1.3,
    )
    figure.canvas.draw()
    norm = axes.transAxes.inverted()
    positions = {
        row["name"]: norm.transform(
            axes.transData.transform([row["patch_fid"], row["dit_fid_5min"]])
        )
        for row in measured
    }
    guides = [
        norm.transform(axes.transData.transform([0, row["dit_fid_5min"]]))[1]
        for row in selected
        if boundary and row["name"] in {"flux2", "kvae"}
    ]
    occupied = []
    for row in sorted(selected, key=lambda r: r["name"] != "flux2"):
        if row["name"] not in positions:
            continue
        anchor = positions[row["name"]]
        color = STYLES[row["series"]][0]
        width = 0.064 if len(row["label"]) <= 4 else 0.089
        offsets = [(0.027 + width / 2, 0), (-0.027 - width / 2, 0), (0, 0.068), (0, -0.068)]
        offsets.extend(
            (0.08 * i, 0.07 * j)
            for j in (1, -1, 2, -2, 3, -3, 0)
            for i in (1, -1, 2, -2, 0, 3, -3)
            if (i, j) != (0, 0)
        )
        choices = []
        for i, (dx, dy) in enumerate(offsets):
            x, y = anchor[0] + dx, anchor[1] + dy
            if not (width / 2 + 0.009 < x < 0.99 - width / 2 and 0.035 < y < 0.965):
                continue
            cost = dx**2 + dy**2 + 0.0001 * i
            cost += sum(1 for guide in guides if abs(y - guide) < 0.036)
            cost += sum(0.4 for guide in guides if (y - guide) * (anchor[1] - guide) < 0)
            cost += sum(
                100
                for u, v, w in occupied
                if abs(x - u) < (width + w) / 2 + 0.018 and abs(y - v) < 0.06
            )
            cost += sum(
                2
                for u, v in positions.values()
                if abs(x - u) < width / 2 + 0.017 and abs(y - v) < 0.041
            )
            choices.append((cost, x, y))
        _, x, y = min(choices)
        occupied.append((x, y, width))
        axes.annotate(
            row["label"],
            xy=anchor,
            xycoords="axes fraction",
            xytext=(x, y),
            textcoords="axes fraction",
            ha="center",
            va="center",
            fontsize=10,
            color=color,
            weight="bold",
            zorder=5,
            bbox=dict(facecolor="white", alpha=0.92, pad=0.5, edgecolor="none"),
            arrowprops=dict(arrowstyle="-", color=color, lw=0.7, shrinkB=7, shrinkA=1),
        )
    table = figure.add_axes((0.568, 0.163, 0.399, 0.599))
    table.set_axis_off()
    table.set_xlim(0, 1)
    table.set_ylim(0, 13)
    for col, (x, title) in enumerate(
        zip(
            (0.02, 0.405, 0.58, 0.77, 0.98),
            ("VAE", "Patch ↓", "DiT ↓", "Class ↑", "Time (ms)" if boundary else "PSNR ↑"),
            strict=True,
        )
    ):
        table.text(
            x,
            12.25,
            title,
            ha="right" if col else "left",
            va="center",
            weight="bold",
            fontsize=11,
            color=INK,
        )
    for i, row in enumerate(selected):
        y = 11.15 - i * 0.965
        if not i % 2:
            table.axhspan(y - 0.47, y + 0.47, color="white")
        color, marker = STYLES[row["series"]]
        table.scatter(0.032, y, color=color, s=53, marker=marker)
        table.text(0.067, y, row["label"], weight="bold", va="center", fontsize=10.4, color=color)
        for x, value in zip(
            (0.405, 0.58, 0.77, 0.98),
            (
                f"{row['patch_fid']:.4f}",
                f"{row['dit_fid_5min']:.2f}",
                f"{row['dit_accuracy_5min']:.1%}",
                f"{row['encode_latency_ms_mean'] + row['decode_latency_ms_mean']:.0f}"
                if boundary
                else f"{row['psnr']:.2f}",
            ),
            strict=True,
        ):
            table.text(x, y, value, ha="right", va="center", fontsize=10.7, color=INK)
    note = (
        f"Table shows {len(selected)} of {len(measured)} measured models."
        if len(selected) < len(measured)
        else f"All {len(measured)} measured models are shown."
    )
    first = f"Lower left is better for both FIDs. Dashed lines mark FLUX.2 full. {note} Class accuracy uses nearest Inception centers."
    second = "Posterior means for reconstruction. Each DiT uses its own frozen VAE, EMA weights, 24 uniform Euler steps and no guidance. PSNR is in dB."
    if boundary:
        first = f"Frontier across {cohort_size} runs. Showing all frontier points and runs matching or beating FLUX.2 patch_fid ({len(measured)} total). Close scores need replication."
        second = "Time adds mean encode and decode latency at 1024² on one RTX 5090. Class uses Inception centroids. DiT uses EMA and 24 uniform Euler steps without guidance."
    figure.text(
        0.054,
        0.06,
        first,
        color=MUTED,
        fontsize=10.5,
    )
    figure.text(
        0.054,
        0.031,
        second,
        color=MUTED,
        fontsize=10.5,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("--minutes", type=int, default=30)
    args = parser.parse_args()
    measured = values(args.minutes)
    selected = select(measured, args.models)
    tag = "-".join(args.models) if args.models else f"{args.minutes}min"
    draw(measured, selected, IMAGE / f"dit-tradeoff-{tag}.png", args.minutes)
    local = [r for r in measured if r.get("screened") and r["group"] == "no DCT"]
    references = [r for r in measured if r["name"] in {"flux2", "kvae"}]
    if len(local) >= 4 and len(references) == 2 and not args.models:
        boundary = frontier(local)
        path = ROOT / f"frontier_{args.minutes}min.csv"
        with path.open("w", newline="") as file:
            fields = list(dict.fromkeys(key for row in boundary for key in row))
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(boundary)
        reference = next(row for row in references if row["name"] == "flux2")
        frontier_names = {r["name"] for r in boundary}
        nearby = [
            row
            for row in local
            if row["patch_fid"] <= reference["patch_fid"] or row["name"] in frontier_names
        ]
        draw(
            nearby,
            references + representatives(boundary, 10),
            IMAGE / f"dit-local-{tag}.png",
            args.minutes,
            boundary,
            len(local),
        )


if __name__ == "__main__":
    main()
