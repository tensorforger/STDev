"""
Steppe H3 -> FLUX.2 translator benchmark cards from the ComfyUI decoder comparison
(scripts/benchmarks/h3_vae_comparison: 1000 Axis-V1 1024 crops, one H3 encode, every decoder path inside ComfyUI):

- h3_quality_bars: one row per decoder (MiniMax-H3, ostris, P-H3-Image, Steppe 1-step), one column per metric
  (patch FID, FID, PSNR, ΔE00), each column with its own zero baseline, values on the bars.
- h3_benchmark_plot: latency at 1024 px (log) against patch FID (log, lower is drawn higher), Steppe points with their
  Pareto curve in the accent color, the H3 decoders grey (style of flux2_benchmark_plot).

Run: python scripts/release/cards/make_h3_benchmark_cards.py [--results-file outputs/benchmarks/h3_vae_comparison/results.json]
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import style
from PIL import Image
from style import Card

RESULTS_FILE = style.STDEV_ROOT / "outputs" / "benchmarks" / "h3_vae_comparison" / "results.json"
DEFAULT_OUTPUT_DIRECTORY = style.ML_ROOT / "tensorforger" / "assets" / "steppe_h3"

PADDING = 32
FOOTER_HEIGHT = 64
SPEED_SIZE = "1024"
FOOTER_SETUP = (
    "1000 Axis-V1 photos (CC BY 4.0), 1024 px, one MiniMax-H3 encode decoded by each path   ·   "
    "patch FID on native 256 px tiles   ·   Steppe: null hff, guidance 1"
)


@dataclass(frozen=True)
class Decoder:
    key: str
    label: str
    ours: bool = False


BAR_DECODERS = (
    Decoder("h3", "MiniMax-H3 VAE"),
    Decoder("ostris", "ostris H3 VAE"),
    Decoder("p_h3", "P-H3-Image VAE"),
    Decoder("steppe_1step", "Steppe → FLUX.2", True),
)


@dataclass(frozen=True)
class Metric:
    key: str
    title: str
    lower_is_better: bool
    digits: int
    unit: str = ""


METRICS = (
    Metric("patch_fid", "PATCH FID", True, 2),
    Metric("fid", "FID", True, 2),
    Metric("psnr", "PSNR", False, 2, " dB"),
    Metric("chroma_ciede2000", "COLOR ΔE00", True, 2),
)


def draw_footer(card: Card, caption: str) -> None:
    overlay = card.overlay
    footer_y = card.height - FOOTER_HEIGHT / 2
    brand_right = style.draw_brand(overlay, (PADDING, footer_y - 10), 20)
    overlay.text((brand_right + 28, footer_y), caption, style.MONO, 15, style.MUTED, "lm")


def build_quality_bars(results: dict) -> Image.Image:
    card = Card()
    style.draw_background(card)
    overlay = card.overlay
    label_width = 420
    column_gap = 56
    top = PADDING + 92
    bottom = card.height - FOOTER_HEIGHT - 40
    left = PADDING + 24 + label_width
    right = card.width - PADDING - 24
    column_width = (right - left - column_gap * (len(METRICS) - 1)) / len(METRICS)
    row_height = (bottom - top) / len(BAR_DECODERS)
    bar_height = min(64.0, row_height * 0.42)
    overlay.rectangle((PADDING, PADDING, card.width - PADDING, bottom + 16), fill=style.BACKGROUND, fill_alpha=0.65)
    overlay.rectangle((PADDING, PADDING, card.width - PADDING, bottom + 16), outline=style.BORDER)

    for row, decoder in enumerate(BAR_DECODERS):
        center_y = top + (row + 0.5) * row_height
        if row:
            overlay.line(
                [(PADDING + 24, top + row * row_height), (right, top + row * row_height)], style.GRID, dash=(5, 6)
            )
        if decoder.ours:
            overlay.circle((PADDING + 40, center_y), 7, fill=style.ACCENT)
        else:
            overlay.rectangle((PADDING + 34, center_y - 6, PADDING + 46, center_y + 6), outline=style.OTHER, width=1.5)
        overlay.text(
            (PADDING + 64, center_y),
            decoder.label,
            style.SANS_MEDIUM if decoder.ours else style.SANS,
            27,
            style.TEXT if decoder.ours else style.TEXT_DIM,
            "lm",
        )

    reference = results["h3"]["metrics"]
    for index, metric in enumerate(METRICS):
        column_left = left + index * (column_width + column_gap)
        values = [results[decoder.key]["metrics"][metric.key] for decoder in BAR_DECODERS]
        best = min(values) if metric.lower_is_better else max(values)
        scale_max = max(values) * 1.32
        overlay.text((column_left, PADDING + 34), metric.title, style.MONO_MEDIUM, 19, style.TEXT, "lm", tracking=1.5)
        direction = "lower is better ↓" if metric.lower_is_better else "higher is better ↑"
        overlay.text((column_left, PADDING + 64), direction, style.MONO, 15, style.MUTED, "lm")
        overlay.line([(column_left, top - 8), (column_left, bottom)], style.BORDER, 1.5)
        for row, (decoder, value) in enumerate(zip(BAR_DECODERS, values, strict=True)):
            center_y = top + (row + 0.5) * row_height
            bar_right = column_left + column_width * value / scale_max
            box = (column_left, center_y - bar_height / 2, bar_right, center_y + bar_height / 2)
            if decoder.ours:
                overlay.rectangle(box, fill=style.ACCENT, radius=4)
            else:
                overlay.rectangle(box, fill=style.OTHER, fill_alpha=0.55, radius=4)
            value_text = f"{value:.{metric.digits}f}{metric.unit}"
            weight = style.MONO_MEDIUM if value == best else style.MONO
            overlay.text(
                (bar_right + 12, center_y - (9 if decoder.ours else 0)),
                value_text,
                weight,
                21,
                style.TEXT if decoder.ours else style.TEXT_DIM,
                "lm",
            )
            if decoder.ours:
                change = value / reference[metric.key] - 1
                delta = (
                    f"{change * 100:+.0f}% vs H3"
                    if metric.key != "psnr"
                    else f"{value - reference['psnr']:+.2f} dB vs H3"
                )
                overlay.text((bar_right + 12, center_y + 17), delta, style.MONO, 15, style.MUTED, "lm")

    draw_footer(card, f"{FOOTER_SETUP}   ·   Steppe = H3 → FLUX.2 translator 200M 1-step + FLUX.2 small decoder")
    return card.render()


@dataclass(frozen=True)
class PlotEntry:
    key: str
    label: str
    ours: bool
    offset: tuple[float, float]
    horizontal: str  # "l", "m", "r"
    vertical: str  # "above", "below", "middle"


PLOT_ENTRIES = (
    PlotEntry("steppe_1step", "Steppe 200M · 1 step", True, (0, -24), "m", "above"),
    PlotEntry("steppe_base", "Steppe 200M base · 30 steps", True, (0, -24), "m", "above"),
    PlotEntry("h3", "MiniMax-H3 VAE", False, (22, 0), "l", "middle"),
    PlotEntry("ostris", "ostris H3 VAE", False, (22, 0), "l", "middle"),
    PlotEntry("p_h3", "P-H3-Image VAE", False, (0, 22), "m", "below"),
)
PARETO_KEYS = ("steppe_1step", "steppe_base")
LATENCY_TICKS = (20, 50, 100, 200, 500, 1000, 2000, 5000)
FID_TICKS = (1.5, 2, 2.5, 3, 4)
LABEL_SIZE = 21
VALUE_SIZE = 15
LABEL_BLOCK_HEIGHT = 48


class LogAxes:
    """log-log mapping of (latency, patch FID) into a plot box; lower FID is drawn higher"""

    def __init__(self, box: style.Box, latency_range: tuple[float, float], fid_range: tuple[float, float]) -> None:
        self.box = box
        self.latency_range = tuple(math.log10(value) for value in latency_range)
        self.fid_range = tuple(math.log10(value) for value in fid_range)

    def x(self, latency: float) -> float:
        left, _, right, _ = self.box
        low, high = self.latency_range
        return left + (math.log10(latency) - low) / (high - low) * (right - left)

    def y(self, fid: float) -> float:
        _, top, _, bottom = self.box
        low, high = self.fid_range
        return top + (math.log10(fid) - low) / (high - low) * (bottom - top)

    def point(self, latency: float, fid: float) -> style.Point:
        return (self.x(latency), self.y(fid))


def latency_of(results: dict, key: str) -> float:
    return results[key]["speed"][SPEED_SIZE]["latency_ms"]


def build_plot(results: dict) -> Image.Image:
    card = Card()
    style.draw_background(card)
    overlay = card.overlay
    latencies = [latency_of(results, entry.key) for entry in PLOT_ENTRIES]
    fids = [results[entry.key]["metrics"]["patch_fid"] for entry in PLOT_ENTRIES]
    latency_range = (min(latencies) / 1.8, max(latencies) * 1.8)
    fid_range = (min(fids) / 1.12, max(fids) * 1.12)
    plot_box = (PADDING + 70, PADDING + 44, card.width - PADDING - 24, card.height - FOOTER_HEIGHT - 48)
    axes = LogAxes(plot_box, latency_range, fid_range)
    left, top, right, bottom = plot_box
    overlay.rectangle((left, top, right, bottom), fill=style.BACKGROUND, fill_alpha=0.65)
    for tick in LATENCY_TICKS:
        if not latency_range[0] <= tick <= latency_range[1]:
            continue
        x = axes.x(tick)
        overlay.line([(x, top), (x, bottom)], style.GRID, dash=(5, 6))
        overlay.text(
            (x, bottom + 12), f"{tick} ms" if tick < 1000 else f"{tick // 1000} s", style.MONO, 16, style.MUTED, "mt"
        )
    for tick in FID_TICKS:
        if not fid_range[0] <= tick <= fid_range[1]:
            continue
        y = axes.y(tick)
        overlay.line([(left, y), (right, y)], style.GRID, dash=(5, 6))
        overlay.text((left - 14, y), f"{tick:g}", style.MONO, 16, style.MUTED, "rm")
    overlay.rectangle((left, top, right, bottom), outline=style.BORDER)
    overlay.text(
        (right, top - 12), "LATENCY AT 1024 PX  →  slower", style.MONO_MEDIUM, 15, style.MUTED, "rd", tracking=1.5
    )
    overlay.text(
        (left, top - 12), "PATCH FID  ·  lower is better  ↑", style.MONO_MEDIUM, 15, style.MUTED, "ld", tracking=1.5
    )

    h3_fid = results["h3"]["metrics"]["patch_fid"]
    overlay.line([(left, axes.y(h3_fid)), (right, axes.y(h3_fid))], style.OTHER, 1, 0.5)
    overlay.text((right - 14, axes.y(h3_fid) - 8), "MiniMax-H3 VAE level", style.MONO, 15, style.MUTED, "rd")

    pareto_points = [axes.point(latency_of(results, key), results[key]["metrics"]["patch_fid"]) for key in PARETO_KEYS]
    overlay.line(pareto_points, style.ACCENT, 2.0, 0.8)
    for entry in PLOT_ENTRIES:
        values = results[entry.key]["metrics"]
        latency = latency_of(results, entry.key)
        x, y = axes.point(latency, values["patch_fid"])
        if entry.ours:
            overlay.circle((x, y), 12, fill=style.ACCENT, alpha=0.18)
            overlay.circle((x, y), 6.5, fill=style.ACCENT)
        else:
            overlay.rectangle((x - 6, y - 6, x + 6, y + 6), fill=style.BACKGROUND)
            overlay.rectangle((x - 6, y - 6, x + 6, y + 6), outline=style.OTHER, width=1.5)
        block_x = x + entry.offset[0]
        block_top = {
            "above": y + entry.offset[1] - LABEL_BLOCK_HEIGHT,
            "below": y + entry.offset[1],
            "middle": y + entry.offset[1] - LABEL_BLOCK_HEIGHT / 2,
        }[entry.vertical]
        overlay.text(
            (block_x, block_top),
            entry.label,
            style.SANS_MEDIUM if entry.ours else style.SANS,
            LABEL_SIZE,
            style.TEXT if entry.ours else style.TEXT_DIM,
            entry.horizontal + "t",
        )
        overlay.text(
            (block_x, block_top + LABEL_BLOCK_HEIGHT),
            f"{values['patch_fid']:.2f}  ·  {latency:.0f} ms",
            style.MONO,
            VALUE_SIZE,
            style.TEXT_DIM if entry.ours else style.MUTED,
            entry.horizontal + "d",
        )

    reduction = 1 - results["steppe_1step"]["metrics"]["patch_fid"] / h3_fid
    callout_x, callout_y = (
        left + 40,
        axes.y(results["steppe_1step"]["metrics"]["patch_fid"])
        + 0.42 * (bottom - axes.y(results["steppe_1step"]["metrics"]["patch_fid"])),
    )
    overlay.text((callout_x, callout_y), f"−{reduction * 100:.0f}%", style.DISPLAY_MEDIUM, 44, style.ACCENT, "ls")
    overlay.text(
        (callout_x, callout_y + 14), "patch FID vs the MiniMax-H3 VAE, 1 step", style.SANS, 18, style.TEXT_DIM, "lt"
    )

    legend_x, legend_y = left + 30, bottom - 34
    overlay.circle((legend_x, legend_y), 6.5, fill=style.ACCENT)
    overlay.text(
        (legend_x + 20, legend_y),
        "Steppe H3 → FLUX.2 (+ FLUX.2 small decoder)",
        style.SANS_MEDIUM,
        19,
        style.TEXT,
        "lm",
    )
    other_x = (
        legend_x + 20 + style.text_width("Steppe H3 → FLUX.2 (+ FLUX.2 small decoder)", style.SANS_MEDIUM, 19) + 36
    )
    overlay.rectangle((other_x - 6, legend_y - 6, other_x + 6, legend_y + 6), outline=style.OTHER, width=1.5)
    overlay.text((other_x + 18, legend_y), "H3 VAE decoders", style.SANS, 19, style.TEXT_DIM, "lm")
    draw_footer(card, f"{FOOTER_SETUP}   ·   batch 1, latent → pixels in ComfyUI, bf16, RTX 5090")
    return card.render()


def main() -> None:
    parser = style.standard_arguments(__doc__)
    parser.set_defaults(output_directory=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--results-file", type=Path, default=RESULTS_FILE)
    arguments = parser.parse_args()
    results = json.loads(arguments.results_file.read_text())
    style.save_card(build_quality_bars(results), arguments.output_directory, "h3_quality_bars")
    style.save_card(build_plot(results), arguments.output_directory, "h3_benchmark_plot")


if __name__ == "__main__":
    main()
