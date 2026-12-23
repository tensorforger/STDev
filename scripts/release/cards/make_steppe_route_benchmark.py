"""Plot measured 2× routes from FLUX.2, Wan 2.1 and MiniMax-H3-Image latents.

All panels share linear time and logarithmic patch FID scales. A curve holds the source VAE, translator
and decoder fixed. Its points vary only the size of the one-step upscaler.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import style
from make_steppe_ayvae_benchmark_plot import RESULTS_DIRECTORY, log_coordinate
from PIL import Image
from style import (
    ACCENT,
    BACKGROUND,
    MONO,
    MONO_MEDIUM,
    SANS_MEDIUM,
    SANS_SEMIBOLD,
    TEXT,
    TEXT_DIM,
    Card,
    Color,
    Layer,
    Point,
)

SOURCES = {"flux_2": "FLUX.2", "wan_2_1": "Wan 2.1", "h3": "MiniMax-H3-Image"}
COLORS = {
    "tiny": (134, 180, 239),
    "small": (184, 155, 237),
    "full": (103, 207, 210),
    "medium": (244, 132, 108),
    "high": ACCENT,
}
NATIVE = ("tiny", "small", "full")
PANEL_LEFT = (126, 888, 1650)
PANEL_WIDTH = 681
TOP = 260
BOTTOM = 939
LATENCY_TICKS = (25, 50, 75, 100, 125, 150, 175, 200)
FID_TICKS = (1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20)
LATENCY_RANGE = (0, 210)


@dataclass(frozen=True)
class Measurement:
    size: str
    latency: float
    patch_fid: float


def expected_curves(source: str) -> dict[str, tuple[str, ...]]:
    """Wan 2.1 has no small FLUX decoder. H3 uses FLUX.2 for the 1.x path."""
    return {
        decoder: ("20M", "200M") if decoder in NATIVE else ("20M", "100M", "500M")
        for decoder in COLORS
        if source != "wan_2_1" or decoder != "small"
    }


def read_results(directory: Path, source: str) -> dict[str, list[Measurement]]:
    curves = {}
    for decoder, sizes in expected_curves(source).items():
        branch = "v1" if decoder in NATIVE else "v2"
        rows = []
        for size in sizes:
            key = f"{source}_{branch}_{size}_{decoder}"
            timing = json.loads((directory / f"{key}_time.json").read_text())
            quality = json.loads((directory / f"{key}_quality.json").read_text())
            if timing["samples"] != 60:
                raise ValueError(f"{key} must have 60 timed samples")
            rows.append(Measurement(size, timing["median"], quality["patch_fid"]))
        curves[decoder] = rows
    return curves


def marker(layer: Layer, point: Point, decoder: str, color: Color) -> None:
    """Squares and diamonds mark 1.x, circles mark 2.0."""
    x, y = point
    layer.circle(point, 15, BACKGROUND)
    if decoder == "small":
        layer.polygon(((x - 16, y), (x, y - 16), (x + 16, y), (x, y + 16)), color)
    elif decoder in NATIVE:
        layer.rectangle(
            (x - 11, y - 11, x + 11, y + 11),
            outline=color,
            fill=color if decoder == "full" else BACKGROUND,
            width=4,
        )
    else:
        layer.circle(
            point, 13, fill=color if decoder == "high" else BACKGROUND, outline=color, width=4
        )


def score_box(
    layer: Layer,
    left: int,
    top: int,
    curves: dict[str, list[Measurement]],
) -> None:
    """Give the minimum patch FID in each family and the latency at that point."""
    right = left + PANEL_WIDTH
    box = left + 24, top, right - 24, top + 149
    layer.rectangle(box, outline=style.BORDER, fill=(19, 22, 26), width=2, radius=12)
    layer.text((left + 46, top + 29), "Lowest patch FID", SANS_SEMIBOLD, 26, TEXT, "lm")
    layer.text((right - 46, top + 29), "Score  /  Time", SANS_MEDIUM, 25, TEXT_DIM, "rm")
    for native, version, y in ((True, "1.x", top + 73), (False, "2.0", top + 116)):
        candidates = [
            (r.patch_fid, r.latency, r.size, decoder)
            for decoder, series in curves.items()
            if (decoder in NATIVE) == native
            for r in series
        ]
        if not candidates:
            continue
        fid, latency, size, decoder = min(candidates)
        color = COLORS[decoder]
        marker(layer, (left + 62, y), decoder, color)
        layer.text(
            (left + 93, y),
            f"{version}   ·   {size}   {decoder.capitalize()}",
            SANS_MEDIUM,
            27,
            color,
            "lm",
        )
        layer.text((right - 46, y), f"{fid:.2f} / {latency:.0f} ms", MONO_MEDIUM, 26, TEXT, "rm")


def draw_panel(
    layer: Layer,
    left: int,
    source: str,
    curves: dict[str, list[Measurement]],
    fid_range: tuple[float, float],
) -> None:
    right = left + PANEL_WIDTH

    def horizontal(latency: float) -> float:
        start, end = LATENCY_RANGE
        if not start <= latency <= end:
            raise ValueError(f"{latency} ms outside latency range {LATENCY_RANGE}")
        return left + (right - left) * (latency - start) / (end - start)

    def vertical(patch_fid: float) -> float:
        return log_coordinate(patch_fid, fid_range, TOP, BOTTOM)

    box = left, TOP, right, BOTTOM
    layer.text((left, 201), SOURCES[source], SANS_SEMIBOLD, 43, TEXT, "lm")
    layer.rectangle(box, fill=BACKGROUND, fill_alpha=0.88)
    for tick in LATENCY_TICKS:
        x = horizontal(tick)
        layer.line([(x, TOP), (x, BOTTOM)], style.BORDER, 1.5, 0.76, (6, 8))
        layer.text((x, BOTTOM + 30), str(tick), MONO, 25, TEXT_DIM, "mm")
    for tick in FID_TICKS:
        if not fid_range[0] <= tick <= fid_range[1]:
            continue
        y = vertical(tick)
        layer.line([(left, y), (right, y)], style.BORDER, 1.5, 0.76, (6, 8))
        layer.text((left - 17, y), f"{tick:g}", MONO, 25, TEXT_DIM, "rm")
    layer.rectangle(box, outline=style.BORDER, width=2)
    positions = {}
    for decoder, rows in curves.items():
        points = [(horizontal(row.latency), vertical(row.patch_fid)) for row in rows]
        positions[decoder] = points
        if len(points) > 1:
            dash = (12, 8) if decoder in ("tiny", "medium") else None
            layer.line(points, COLORS[decoder], 4.5, 0.86, dash)
    for decoder, points in positions.items():
        for point in points:
            marker(layer, point, decoder, COLORS[decoder])

    ys = [y for points in positions.values() for _, y in points]
    if min(ys) > TOP + 195:
        score_box(layer, left, TOP + 23, curves)
    elif max(ys) < BOTTOM - 195:
        score_box(layer, left, BOTTOM - 172, curves)


def draw_legend(layer: Layer) -> None:
    """List the upscaler sizes in order and the decoder for each curve."""
    for y, version, sizes in [
        (1071, "Steppe 1.x", "20M  →  200M"),
        (1175, "Steppe 2.0", "20M  →  100M  →  500M"),
    ]:
        layer.text((72, y), version, SANS_SEMIBOLD, 36, TEXT, "lm")
        layer.text((331, y), sizes, MONO_MEDIUM, 28, TEXT_DIM, "lm")
    for x, y, decoder, label in [
        (921, 1071, "tiny", "Tiny"),
        (1374, 1071, "full", "Full"),
        (1884, 1071, "small", "FLUX.2 Small"),
        (921, 1175, "medium", "AyVAE Medium"),
        (1374, 1175, "high", "AyVAE High"),
    ]:
        color = COLORS[decoder]
        layer.line(
            [(x - 40, y), (x + 40, y)],
            color,
            4.5,
            1.0,
            (12, 8) if decoder in ("tiny", "medium") else None,
        )
        marker(layer, (x, y), decoder, color)
        layer.text((x + 65, y), label, SANS_SEMIBOLD, 34, color, "lm")
    layer.text((1844, 1175), "H3 via FLUX.2 in 1.x", SANS_MEDIUM, 31, TEXT_DIM, "lm")


def build(directory: Path) -> Image.Image:
    results = {source: read_results(directory, source) for source in SOURCES}
    scores = [r.patch_fid for c in results.values() for series in c.values() for r in series]
    if not all(math.isfinite(score) and score > 0 for score in scores):
        raise ValueError("Expected finite, positive patch FID measurements")
    limits = min(1.38, min(scores) * 0.9), max(scores) * 1.12
    card = Card()
    style.draw_background(card)
    layer = card.overlay
    layer.text((68, 68), "Steppe   /   2× from the same latent", style.DISPLAY, 53, TEXT, "lm")
    layer.text((2329, 68), "512 → 1024 px   ·   One-step models", MONO_MEDIUM, 32, TEXT_DIM, "rm")
    layer.line([(68, 120), (2331, 120)], style.BORDER, 2)
    for left, source in zip(PANEL_LEFT, SOURCES, strict=True):
        draw_panel(layer, left, source, results[source], limits)
    draw_legend(layer)
    layer.line([(68, 1242), (2331, 1242)], style.BORDER, 2)
    style.draw_brand(layer, (67, 1277), 30)
    layer.text((310, 1293), "↑ Lower patch FID", SANS_SEMIBOLD, 29, TEXT, "lm")
    layer.text((639, 1293), "Time to RGB (ms) →", SANS_SEMIBOLD, 29, TEXT, "lm")
    layer.text(
        (2331, 1293),
        "Axis-V1  ·  1,000 photos  ·  RTX 5090  ·  BF16  ·  batch 1  ·  median ms",
        MONO,
        24,
        TEXT_DIM,
        "rm",
    )
    return card.render()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-directory", type=Path, default=RESULTS_DIRECTORY / "routes")
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    style.save_card(
        build(args.results_directory), args.output_directory, "steppe_routes_benchmark", 94
    )


if __name__ == "__main__":
    main()
