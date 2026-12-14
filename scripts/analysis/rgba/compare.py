"""Plot quantitative, fixed-example RGBA results in the local development directory."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    research_run_directory,
)

DESTINATION = DEV_DIRECTORY / "ar10_rgba" / "images"
DATA = BENCHMARK_DATA_DIRECTORY / "rgba_layers_v1"
EXAMPLES = [
    ("Brush", 2, 0),
    ("Artwork", 96, 0),
    ("Thin type", 266, 0),
    ("Lettering", 258, 1),
    ("Fur", 1024, 1),
    ("Hair", 1520, 1),
    ("Glass", 1666, 0),
    ("Smoke", 1655, 0),
    ("Bubble", 1684, 1),
]
BACKGROUND = "#101b28"
INK = "#f5f6ef"
MUTED = "#b5c3d2"
ACCENT = "#86ddca"
SIDE = 256


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def folder(name: str) -> Path:
    if name in ("0133", "oracle", "conversion", "ming"):
        return BENCHMARK_OUTPUTS_DIRECTORY / "ar10_rgba" / ("reference_" + name)
    return research_run_directory("ar10_rgba", "run_" + name) / "benchmark"


def matte(image: np.ndarray) -> np.ndarray:
    """[H,W,4] bytes to white-on-black [H,W,3] opacity."""
    return np.repeat(image[:, :, 3:], 3, axis=2)


def composite(image: np.ndarray, mode: str) -> np.ndarray:
    """[H,W,4] byte RGBA to an opaque [H,W,3] byte RGB render."""
    h, w = image.shape[:2]
    base = np.array([35, 48, 70])
    if mode == "white":
        base = np.array([239, 236, 230])
    if mode == "split":
        base = np.where(np.arange(w)[None, :, None] < w // 2, base, np.array([232, 226, 210]))
    if mode == "chroma":
        base = np.array([63, 147, 167])
    a = image[:, :, 3:].astype(np.float32) / 255
    return np.rint(a * image[:, :, :3] + (1 - a) * base).clip(0, 255).astype(np.uint8)


def examples() -> None:
    targets = np.load(DATA / "rgba.npy", mmap_mode="r")
    assets = json.loads((DATA / "manifest.json").read_text())["assets"]
    rows = [
        (2, 0),
        (8, 0),
        (96, 0),
        (100, 0),
        (266, 0),
        (257, 0),
        (258, 1),
        (649, 0),
        (1024, 1),
        (1186, 0),
        (1520, 1),
        (1518, 0),
        (1655, 0),
        (1666, 0),
        (1672, 1),
        (1684, 0),
    ]
    tile = 230
    sheet = Image.new("RGB", (4 * (tile + 16) + 32, 4 * (tile + 44) + 136), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((24, 16), "AR10   /   Held-out foregrounds", font=font(28, True), fill=INK)
    draw.text(
        (24, 58),
        "The two halves of each example use different backgrounds.",
        font=font(18),
        fill=MUTED,
    )
    for k, (index, view) in enumerate(rows):
        row = assets[index]
        x = 24 + (k % 4) * (tile + 16)
        y = 100 + (k // 4) * (tile + 44)
        kind = row["kind"].removeprefix("aim_").capitalize()
        image = Image.fromarray(composite(targets[index, view], "split"))
        sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
        draw.text(
            (x, y + tile + 6),
            f"{index:04d}   {kind}",
            font=font(16),
            fill=ACCENT if row["trusted"] else INK,
        )
    draw.text(
        (24, sheet.height - 32),
        "Teal labels have native foreground colors. White labels are scored on alpha only.",
        font=font(17),
        fill=MUTED,
    )
    sheet.save(DESTINATION / "held-out.png")


def compare(names: list[str], tag: str, mode: str) -> None:
    targets = np.load(DATA / "rgba.npy", mmap_mode="r")
    decoded = {
        name: np.load(folder(name) / "roundtrips.npy", mmap_mode="r").reshape(targets.shape)
        for name in names
    }
    rows = [x for x in EXAMPLES if mode.startswith("alpha") or not 1024 <= x[1] < 1684]
    width = SIDE + 12
    sheet = Image.new(
        "RGB", (width * (1 + len(names)) + 42, (SIDE + 39) * len(rows) + 128), BACKGROUND
    )
    draw = ImageDraw.Draw(sheet)
    label = {
        "alpha": "Opacity",
        "alpha_error": "Absolute opacity error × 5",
        "fringe": "Absolute RGB error on dark blue × 5",
        "split": "Two backgrounds",
        "white": "Light background",
        "chroma": "Blue-green background",
        "dark": "Dark background",
    }[mode]
    draw.text((26, 17), "AR10    /    " + label, font=font(28, True), fill=INK)
    for j, key in enumerate(["Target", *names]):
        draw.text(
            (26 + j * width, 65),
            {"ming": "Ming · 16", "oracle": "0133 + true alpha"}.get(key, key),
            font=font(20, True),
            fill=ACCENT if j == 0 else INK,
        )
    for i, (category, index, view) in enumerate(rows):
        y = 102 + i * (SIDE + 39)
        source = targets[index, view]
        for j, rgba in enumerate([source, *[a[index, view] for a in decoded.values()]]):
            x = 26 + j * width
            if mode.startswith("alpha"):
                original = matte(source)
                display = matte(rgba)
            else:
                original = composite(source, mode)
                display = composite(rgba, mode)
            error = np.abs(display.astype(float) - original)
            if j and mode in ("alpha_error", "fringe"):
                display = np.clip(5 * error, 0, 255).astype(np.uint8)
            sheet.paste(Image.fromarray(display), (x, y))
            caption = (
                f"{category}   /   {index:04d}.{view}"
                if j == 0
                else f"MAE   {error.mean():.2f} / 255"
            )
            draw.text((x, y + SIDE + 4), caption, font=font(16), fill=ACCENT if j == 0 else MUTED)
    sheet.save(DESTINATION / f"{tag}-{mode}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--tag", default="reference")
    args = parser.parse_args()
    DESTINATION.mkdir(exist_ok=True, parents=True)
    examples()
    if args.names:
        for mode in ("alpha", "alpha_error", "split", "dark", "fringe"):
            compare(args.names, args.tag, mode)


if __name__ == "__main__":
    main()
