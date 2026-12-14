"""Local PNG score tables and matched decoder renderings for the AR09 follow-up."""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, IMAGES, ROOT
from distill_summary import generation, steppe
from response_controls import directory, read

PAPER = "#F7F9FC"
INK = "#10273F"
TEXT = "#40566D"
ACCENT = "#007962"
HIGHLIGHT = "#D4F1E9"
CAUTION = "#A34716"
NAMES = {
    "0133": "Full local KVAE",
    "0141": "WiT  /  30 min",
    "0143": "Wide WiT  /  30 min",
    "0144": "Frozen WiT  /  90 min",
    "0148": "Clean RGB",
    "0149": "Steppe RGB",
    "0150": "Signed detail",
    "0151": "Hidden features",
    "0152": "WiT  /  4 blocks",
    "0153": "Narrow KVAE",
    "0154": "WiT  /  2 blocks",
    "0155": "Preview  /  3 conv",
    "0156": "Wide WiT  /  6 blocks",
    "0157": "4 × 384 + latent",
    "0158": "3 conv  /  2×4",
    "0159": "4 conv  /  2×2×2",
    "0160": "Clean continuation",
    "0161": "Stronger Gram",
    "0162": "Full-res refinement",
    "0163": "Refine + Gram",
    "0164": "Photos only",
    "0165": "Teacher only",
    "0166": "Half and half",
    "0167": "Mix + early features",
    "0168": "Late conditioning",
    "0169": "6 × 384 + latent",
    "0170": "5 conv  /  2×2×2",
    "0171": "2 × 384 + latent",
}
CROPS = (
    (0, 414, 284),
    (1, 410, 336),
    (8, 270, 296),
    (13, 242, 110),
    (16, 324, 331),
    (24, 244, 442),
)


def label(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    size: int = 20,
    bold: bool = False,
    color: str = INK,
    anchor: str = "lm",
) -> None:
    face = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    draw.text((int(x), int(y)), text, font=face, fill=color, anchor=anchor)


def page(
    width: int, height: int, title: str, subtitle: str
) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    canvas = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(canvas)
    label(draw, 38, 47, title, 34, True)
    label(draw, 40, 95, subtitle, 19, False, TEXT)
    return canvas, draw


def save(image: Image.Image, filename: str) -> None:
    IMAGES.mkdir(exist_ok=True, parents=True)
    file = IMAGES / (filename + ".png")
    image.save(file, compress_level=4)
    print(file, flush=True)


def scores(names: list[str], tag: str, caption: str, title: str) -> None:
    data = read(ROOT / "scores.json")
    width = 1680
    height = 342 + len(names) * 59
    sheet, draw = page(
        width,
        height,
        title,
        "Axis v1 1k  /  1024² RGB  /  Posterior means  /  No HFF          Steppe and DiT use identical generated codes across all decoders.",
    )
    fields = [
        ("decoder_parameters", "M params", 424, 2, 1e-6, False),
        ("ms", "ms", 566, 2, 1, False),
        ("patch_fid", "Patch FID", 716, 4, 1, False),
        ("psnr", "PSNR", 835, 2, 1, True),
        ("steppe_patch_fid", "Patch FID", 990, 4, 1, False),
        ("steppe_psnr", "PSNR", 1113, 2, 1, True),
        ("dit_fid", "FID", 1253, 2, 1, False),
        ("dit_kid", "KID ×1k", 1400, 2, 1000, False),
        ("dit_class_accuracy", "Class %", 1558, 2, 100, True),
    ]
    for left, right, head in [
        (33, 348, "Decoder"),
        (354, 633, "Size and speed"),
        (640, 901, "Reconstruction"),
        (908, 1178, "Steppe 2×"),
        (1185, 1642, "Imagenette DiT"),
    ]:
        draw.rounded_rectangle((left, 132, right, 179), 9, fill="#DDE9F2")
        label(draw, (left + right) / 2, 155, head, 21, True, anchor="mm")
    label(draw, 48, 210, "Run", 18, True, TEXT)
    label(draw, 119, 210, "Variant", 18, True, TEXT)
    for _, field, x, _, _, maximize in fields:
        label(draw, x, 210, field + (" ↑" if maximize else " ↓"), 18, True, TEXT, "mm")
    if tag.startswith("round") and tag[5:].isdigit():
        start = 4 * (int(tag[5:]) - 1)
        candidates = [name for name in names if start <= int(name) < start + 4]
        legend = "Green marks the best value in this round."
    else:
        candidates = [name for name in names if name != BASE]
        legend = "Green marks the best student value."
    for i, name in enumerate(names):
        y = 256 + 59 * i
        if not i % 2:
            draw.rectangle((33, y - 27, width - 38, y + 27), fill="#EAF0F5")
        label(draw, 47, y, name, 19, True, TEXT)
        label(draw, 119, y, NAMES[name], 18, True if name == BASE else False)
        for key, _, x, precision, scale, maximize in fields:
            value = data[name][key]
            best = name in candidates and value == (max if maximize else min)(
                data[n][key] for n in candidates
            )
            if best:
                draw.rounded_rectangle((x - 55, y - 22, x + 55, y + 22), 8, fill=HIGHLIGHT)
            label(
                draw,
                x,
                y,
                f"{value * scale:.{precision}f}",
                21,
                best,
                ACCENT if best else INK,
                "mm",
            )
    label(draw, 40, height - 79, caption, 18, True, TEXT)
    label(
        draw,
        40,
        height - 40,
        "Standard benchmark times on RTX 5090, batch one. Steppe uses 30 Euler steps. DiT uses 3,925 generations at 128². "
        + legend,
        17,
        False,
        TEXT,
    )
    save(sheet, tag + "-scores")


def axis(names: list[str], tag: str, mode: str) -> None:
    w = 222
    gap = 9
    x0 = 279
    rows = len(names)
    canvas, draw = page(
        x0 + (w + gap) * len(CROPS) + 28,
        215 + (w + gap) * rows,
        "Same 0133 codes, different decoders"
        if mode == "axis"
        else "Same 2× upscaler, different decoders",
        "Axis v1 1k  /  Native 222 × 222 details  /  "
        + (
            "Posterior means"
            if mode == "axis"
            else "Original 0133 Steppe, 30 Euler steps at shift 2"
        )
        + "  /  All images use the same locations.",
    )
    for i, (index, x, y) in enumerate(CROPS):
        left = x0 + (w + gap) * i
        label(draw, left + w / 2, 144, f"Axis {index:04d}", 19, True, TEXT, "mm")
        for j, name in enumerate(names):
            source = directory(name) / "benchmark" if mode == "axis" else steppe(name)
            with Image.open(source / "images" / f"{index:04d}.png") as image:
                assert image.size == (1024, 1024)
                canvas.paste(image.crop((x, y, x + w, y + w)), (left, 170 + (w + gap) * j))
    for j, name in enumerate(names):
        center = 170 + (w + gap) * j + w // 2
        label(draw, 40, center - 21, name, 22, True, ACCENT if name == BASE else INK)
        label(draw, 40, center + 19, NAMES[name], 18, False, TEXT)
    save(canvas, tag + "-" + mode)


def generation_panels(names: list[str], tag: str) -> None:
    size = 128
    columns = 10
    x0 = 274
    canvas, draw = page(
        x0 + (size + 9) * columns + 27,
        168 + len(names) * (size + 10),
        "Identical DiT samples decoded at native size",
        "Imagenette 128²  /  Fixed 0133 DiT, EMA, 24 Euler steps  /  First ten samples, same noise, same labels and same order.",
    )
    for i, name in enumerate(names):
        center = 133 + i * (size + 10) + size // 2
        label(draw, 40, center - 21, name, 22, True, ACCENT if name == BASE else INK)
        label(draw, 40, center + 19, NAMES[name], 18, False, TEXT)
        photos = np.load(generation(name) / "samples.npy", mmap_mode="r")
        for col in range(columns):
            canvas.paste(Image.fromarray(photos[col]), (x0 + (size + 9) * col, center - size // 2))
    save(canvas, tag + "-dit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("names", nargs="+", choices=list(NAMES))
    parser.add_argument(
        "--caption",
        default="Fixed encoder and raw weights. The original 0133 decoder is the quality reference.",
    )
    parser.add_argument("--title", default="Decoder distillation with a frozen 0133 encoder")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    scores(args.names, args.tag, args.caption, args.title)
    if not args.table:
        for mode in ("axis", "steppe"):
            axis(args.names, args.tag, mode)
        generation_panels(args.names, args.tag)


if __name__ == "__main__":
    main()
