"""
Patch FID against time for the VAE roundtrip suite (`scripts/benchmarks/vae_roundtrip.py --vae all --speed`): one
panel with the decode latency, one with encode + decode, both batch 1 at 1024², and the markdown table of all metrics.

Run:
    python scripts/analysis/vae_roundtrip/plot.py --results-directory outputs/benchmarks/vae_roundtrip_axis_v1_1k_suite
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

INK = "#162C46"
MUTED = "#49617B"
PAPER = "#F5F8FB"
GRID = "#E3EBF2"
SPINE = "#D1DFEA"
FAMILIES = {
    "AyVAE": ("#00897A", "o", "AyVAE (ours)"),
    "FLUX.2": ("#3A5BA8", "D", "FLUX.2 decoders"),
    "Other": ("#7D8FA3", "s", "Other VAEs"),
}
LABEL_OFFSETS = [(9, -4), (9, 6), (9, -14), (-9, -4), (-9, 6), (-9, -14), (0, 12), (0, -18), (9, 16), (-9, 16)]


def load_rows(results_directory: Path) -> list[dict]:
    rows = []
    for path in sorted(results_directory.glob("*/metrics.json")):
        metrics = json.loads(path.read_text())
        speed = metrics["speed"]
        rows.append(
            {
                "name": path.parent.name,
                "label": metrics["settings"]["label"],
                "family": metrics["settings"]["family"],
                **metrics["quality"],
                "encode_ms": speed["encode"]["latency_ms_mean"],
                "decode_ms": speed["decode"]["latency_ms_mean"],
                "roundtrip_ms": speed["encode"]["latency_ms_mean"] + speed["decode"]["latency_ms_mean"],
                "weights_mb": speed["weights_mb"]["all"],
                "encode_peak_mb": speed["encode"]["peak_vram_mb"],
                "decode_peak_mb": speed["decode"]["peak_vram_mb"],
            }
        )
    return sorted(rows, key=lambda row: row["patch_fid"])


def markdown_table(rows: list[dict]) -> str:
    header = (
        "| VAE | Patch FID ↓ | FID ↓ | PSNR, dB ↑ | LPIPS ↓ | ΔE00 ↓ | Color shift ↓ | Encode ms ↓ | Decode ms ↓ "
        "| Encode peak MiB ↓ | Decode peak MiB ↓ | Weights MiB |\n|---|" + "---:|" * 11
    )
    lines = [header]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['patch_fid']:.3f} | {row['fid']:.3f} | {row['psnr']:.2f} | {row['lpips']:.4f} "
            f"| {row['ciede2000']:.3f} | {row['color_shift']:.3f} | {row['encode_ms']:.1f} | {row['decode_ms']:.1f} "
            f"| {row['encode_peak_mb']:,.0f} | {row['decode_peak_mb']:,.0f} | {row['weights_mb']:,.0f} |"
        )
    return "\n".join(lines)


def place_labels(axes: plt.Axes, rows: list[dict], key: str) -> None:
    """Direct labels beside each point; each takes the first candidate offset that overlaps no placed label."""
    figure = axes.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    occupied = [axes.transData.transform((row[key], row["patch_fid"])) for row in rows]
    occupied = [(x - 6, y - 6, x + 6, y + 6) for x, y in occupied]
    for row in sorted(rows, key=lambda row: row[key]):
        for dx, dy in LABEL_OFFSETS:
            text = axes.annotate(
                row["label"],
                (row[key], row["patch_fid"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx > 0 else "right" if dx < 0 else "center",
                va="center",
                fontsize=9.6,
                color=INK,
            )
            box = text.get_window_extent(renderer)
            inside = axes.get_window_extent(renderer)
            overlaps = any(
                box.x0 < x1 and box.x1 > x0 and box.y0 < y1 and box.y1 > y0 for x0, y0, x1, y1 in occupied
            )
            fits = box.x0 >= inside.x0 and box.x1 <= inside.x1 and box.y0 >= inside.y0 and box.y1 <= inside.y1
            if not overlaps and fits or (dx, dy) == LABEL_OFFSETS[-1]:
                occupied.append((box.x0, box.y0, box.x1, box.y1))
                break
            text.remove()


def draw_panel(axes: plt.Axes, rows: list[dict], key: str, title: str) -> None:
    axes.set_facecolor("white")
    axes.grid(color=GRID, linewidth=1, zorder=0, which="major")
    axes.tick_params(which="both", labelsize=10.5, colors=MUTED, length=0, pad=7)
    for spine in axes.spines.values():
        spine.set_edgecolor(SPINE)
    for family, (color, marker, _) in FAMILIES.items():
        subset = [row for row in rows if row["family"] == family]
        axes.scatter(
            [row[key] for row in subset],
            [row["patch_fid"] for row in subset],
            s=90 if family == "AyVAE" else 62,
            marker=marker,
            color=color,
            edgecolor="white",
            linewidth=2,
            zorder=4,
        )
    axes.set_xscale("log")
    axes.set_yscale("log")
    formatter = FuncFormatter(lambda value, _: f"{value:g}")
    for axis in (axes.xaxis, axes.yaxis):
        axis.set_major_formatter(formatter)
        axis.set_minor_formatter(FuncFormatter(lambda value, _: ""))
    axes.set_yticks([0.2, 0.5, 1, 2, 5, 10])
    values = [row[key] for row in rows]
    ticks = [mantissa * 10.0**exponent for exponent in range(-2, 4) for mantissa in (1, 2, 5)]
    axes.set_xticks([tick for tick in ticks if 0.7 * min(values) <= tick <= 1.4 * max(values)])
    axes.margins(x=0.18, y=0.12)
    axes.set_xlabel(title, fontsize=11.5, color=INK, labelpad=10)
    place_labels(axes, rows, key)


def draw(rows: list[dict], path: Path) -> None:
    figure, (decode_axes, roundtrip_axes) = plt.subplots(
        1, 2, figsize=(15, 7.6), dpi=140, facecolor=PAPER, sharey=True, gridspec_kw={"wspace": 0.06}
    )
    figure.subplots_adjust(left=0.065, right=0.985, top=0.8, bottom=0.11)
    figure.text(0.065, 0.93, "Image VAE roundtrip: patch FID against time", fontsize=22, color=INK, weight="bold")
    figure.text(
        0.065,
        0.885,
        f"Axis v1 1k, {len(rows)} VAEs   /   1024², bf16, deterministic latents, no HFF   /   "
        "time: batch 1, eager, RTX 5090, mean of 10 calls",
        color=MUTED,
        fontsize=11.5,
    )
    figure.legend(
        handles=[
            Line2D([], [], marker=marker, color=color, markersize=9, linestyle="", label=label)
            for color, marker, label in FAMILIES.values()
        ],
        ncols=3,
        loc="upper left",
        bbox_to_anchor=(0.06, 0.87),
        labelcolor=INK,
        frameon=False,
        fontsize=11,
    )
    draw_panel(decode_axes, rows, "decode_ms", "Decode time, ms  (log scale)")
    draw_panel(roundtrip_axes, rows, "roundtrip_ms", "Encode + decode time, ms  (log scale)")
    decode_axes.set_ylabel("Roundtrip patch FID  (log scale, lower is better)", fontsize=11.5, color=INK, labelpad=10)
    figure.savefig(path, facecolor=PAPER)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="default: <results directory>/patch_fid_vs_time.png")
    arguments = parser.parse_args()
    rows = load_rows(arguments.results_directory)
    output = arguments.output or arguments.results_directory / "patch_fid_vs_time.png"
    draw(rows, output)
    (arguments.results_directory / "summary.md").write_text(markdown_table(rows) + "\n")
    print(markdown_table(rows))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
