"""Draw the 2× Axis-V1 results from benchmark_ayvae_2d.py.

Each solid curve holds the AyVAE decoder fixed and varies the upscaler.
The pixel baselines start from the same 512 px latent and decode before enlarging.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import style
from PIL import Image
from style import (
    ACCENT,
    BACKGROUND,
    MONO,
    MONO_MEDIUM,
    SANS_MEDIUM,
    TEXT,
    TEXT_DIM,
    Card,
    Color,
    Layer,
    Point,
)

RESULTS_DIRECTORY = style.STDEV_ROOT / "outputs" / "benchmarks" / "steppe2_release_axis"
PLOT = (130, 178, 2344, 1174)
LATENCY_RANGE = (1.6, 1110)
FID_RANGE = (1.01, 11.2)
LATENCY_TICKS = (2, 5, 10, 20, 50, 100, 200, 500, 1000)
FID_TICKS = (1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)
EFFORTS = {"high": ACCENT, "medium": (105, 209, 221), "low": (189, 158, 234)}
STEPPE = {"20M_1step": "20M", "100M_1step": "100M", "500M_1step": "500M", "500M_base": "500M base"}
PIXEL = {"span": "SPAN", "bicubic": "Bicubic", "esrgan": "Real-ESRGAN"}
OFFSETS = {
    "20M_1step_high": (0, 51, "m"),
    "100M_1step_high": (-24, -64, "r"),
    "500M_1step_high": (32, -70, "m"),
    "500M_base_high": (0, -62, "m"),
    "20M_1step_medium": (-28, -35, "r"),
    "100M_1step_medium": (-10, -65, "m"),
    "500M_1step_medium": (12, 72, "l"),
    "500M_base_medium": (0, 73, "m"),
    "20M_1step_low": (-32, -66, "m"),
    "100M_1step_low": (-6, -56, "m"),
    "500M_1step_low": (0, 55, "m"),
    "500M_base_low": (0, -57, "m"),
    "span_high": (28, -6, "l"),
    "span_medium": (0, -56, "m"),
    "bicubic_high": (-28, -10, "r"),
    "bicubic_medium": (26, 22, "l"),
    "esrgan_high": (25, -10, "l"),
    "esrgan_medium": (-8, 55, "m"),
}


def log_coordinate(value: float, limits: tuple[float, float], start: float, end: float) -> float:
    lower, upper = limits
    if not lower <= value <= upper:
        raise ValueError(f"{value} outside plot range {limits}")
    return start + (end - start) * math.log(value / lower) / math.log(upper / lower)


def horizontal(latency: float) -> float:
    return log_coordinate(latency, LATENCY_RANGE, PLOT[0], PLOT[2])


def vertical(patch_fid: float) -> float:
    return log_coordinate(patch_fid, FID_RANGE, PLOT[1], PLOT[3])


@dataclass(frozen=True)
class Measurement:
    method: str
    effort: str
    latency: float
    patch_fid: float

    @property
    def point(self) -> Point:
        return horizontal(self.latency), vertical(self.patch_fid)

    @property
    def color(self) -> Color:
        return EFFORTS[self.effort]


def read_results(directory: Path) -> dict[str, Measurement]:
    results = {}
    for effort in EFFORTS:
        for method in [*STEPPE, *PIXEL]:
            if effort == "low" and method in PIXEL:
                continue
            key = f"{method}_{effort}"
            metrics = json.loads((directory / f"{key}_quality.json").read_text())
            timings = json.loads((directory / f"{key}_time.json").read_text())
            if timings["samples"] != 60:
                raise ValueError(f"Expect 60 measured calls for {key}")
            results[key] = Measurement(method, effort, timings["median"], metrics["patch_fid"])
    return results


def marker(layer: Layer, point: Point, color: Color, latent: bool) -> None:
    x, y = point
    if latent:
        layer.circle(point, 18, color, alpha=0.16)
        layer.circle(point, 11, color, BACKGROUND, 2.5)
    else:
        layer.rectangle((x - 10, y - 10, x + 10, y + 10), outline=color, fill=BACKGROUND, width=3.5)


def draw_axes(layer: Layer) -> None:
    left, top, right, bottom = PLOT
    layer.rectangle(PLOT, fill=BACKGROUND, fill_alpha=0.79)
    for tick in LATENCY_TICKS:
        x = horizontal(tick)
        layer.line([(x, top), (x, bottom)], style.BORDER, 1.5, 0.75, (6, 8))
        layer.text((x, bottom + 24), f"{tick:g} ms", MONO, 25, TEXT_DIM, "mt")
    for tick in FID_TICKS:
        y = vertical(tick)
        layer.line([(left, y), (right, y)], style.BORDER, 1.5, 0.75, (6, 8))
        layer.text((left - 20, y), f"{tick:g}", MONO, 25, TEXT_DIM, "rm")
    layer.rectangle(PLOT, outline=style.BORDER, width=1.5)
    layer.text(
        (left, top - 39), "↑   LOWER PATCH FID", MONO_MEDIUM, 24, TEXT_DIM, "lm", tracking=1.5
    )
    layer.text(
        (right, top - 39),
        "UPSCALE + DECODE TIME   →",
        MONO_MEDIUM,
        24,
        TEXT_DIM,
        "rm",
        tracking=1.5,
    )


def draw_label(layer: Layer, key: str, measurement: Measurement) -> None:
    dx, dy, anchor = OFFSETS[key]
    x, y = measurement.point
    title = (STEPPE | PIXEL)[measurement.method]
    size = 31 if measurement.method in STEPPE else 29
    number = f"{measurement.patch_fid:.2f} · {measurement.latency:.1f} ms"
    if abs(dy) > 80:
        layer.line([(x, y), (x + dx, y + dy - math.copysign(43, dy))], measurement.color, 1.8, 0.72)
    layer.text((x + dx, y + dy - 18), title, SANS_MEDIUM, size, TEXT, anchor + "m")
    layer.text((x + dx, y + dy + 19), number, MONO, 23, measurement.color, anchor + "m")


def build(directory: Path) -> Image.Image:
    results = read_results(directory)
    card = Card()
    style.draw_background(card)
    layer = card.overlay
    layer.text((66, 65), "Steppe-AyVAE  /  2×", style.DISPLAY, 51, TEXT, "lm")
    layer.text((614, 65), "512 → 1024 px", MONO, 33, TEXT_DIM, "lm")
    layer.text((1340, 65), "AYVAE DECODE", MONO_MEDIUM, 23, TEXT_DIM, "lm", tracking=1.6)
    for (effort, color), x in zip(EFFORTS.items(), (1615, 1858, 2155), strict=True):
        layer.line([(x - 26, 65), (x + 26, 65)], color, 4)
        marker(layer, (x, 65), color, True)
        layer.text((x + 43, 65), effort.capitalize(), style.SANS_SEMIBOLD, 32, color, "lm")
    draw_axes(layer)
    for effort, color in EFFORTS.items():
        points = [results[f"{method}_{effort}"].point for method in STEPPE]
        layer.line(points, color, 4, 0.83)
    for key, measurement in results.items():
        draw_label(layer, key, measurement)
    for measurement in results.values():
        marker(layer, measurement.point, measurement.color, measurement.method in STEPPE)
    high, medium = results["500M_1step_high"], results["500M_1step_medium"]
    layer.text(
        (225, 315),
        "500M ONE-STEP   /   HIGH → MEDIUM",
        MONO_MEDIUM,
        23,
        TEXT_DIM,
        "lm",
        tracking=1.6,
    )
    layer.text(
        (225, 394),
        f"{high.latency - medium.latency:.0f} ms less",
        style.DISPLAY,
        65,
        EFFORTS["medium"],
        "lm",
    )
    layer.text(
        (225, 463),
        f"Patch FID   {high.patch_fid:.2f} → {medium.patch_fid:.2f}",
        SANS_MEDIUM,
        32,
        TEXT,
        "lm",
    )
    y = 1291
    style.draw_brand(layer, (60, y - 15), 30)
    marker(layer, (290, y), TEXT, True)
    layer.text((318, y), "Steppe  ·  1 step or 6 for base", SANS_MEDIUM, 26, TEXT, "lm")
    marker(layer, (760, y), TEXT, False)
    layer.text((784, y), "Decode first", SANS_MEDIUM, 26, TEXT, "lm")
    layer.text(
        (2344, y),
        "Axis-V1  ·  1,000 photos  ·  RTX 5090  ·  BF16  ·  batch 1  ·  median ms",
        MONO,
        24,
        TEXT_DIM,
        "rm",
    )
    return card.render()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-directory", type=Path, default=RESULTS_DIRECTORY)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    style.save_card(
        build(arguments.results_directory), arguments.output_directory, "steppe_ayvae_benchmark", 94
    )


if __name__ == "__main__":
    main()
