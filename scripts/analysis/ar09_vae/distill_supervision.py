"""Show both supervision targets and four reconstructions for one held-out code."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, EXPERIMENT, SUITE
from distill_panels import ACCENT, INK, TEXT, label, page, save
from distill_targets import saved
from response_controls import directory, read


def bytes_view(pixels: np.ndarray) -> Image.Image:
    """Map [320,320,3] RGB values on a 0–255 scale to a lossless tile."""
    assert pixels.shape == (320, 320, 3)
    return Image.fromarray(pixels.clip(0, 255).round().astype(np.uint8))


def code_view() -> Image.Image:
    """Display three channels of the same [32,128,128] posterior mean as normalized false color."""
    codes = EXPERIMENT.maps(True)[0][0, :3].transpose(1, 2, 0)
    lower, upper = np.quantile(codes, (0.01, 0.99), axis=(0, 1))
    region = codes[32:72, 48:88]
    normalized = ((region - lower) / (upper - lower)).clip(0, 1)
    return Image.fromarray((255 * normalized).round().astype(np.uint8)).resize(
        (320, 320), Image.Resampling.NEAREST
    )


def chart() -> None:
    image, draw = page(
        1554,
        1564,
        "The same latent code, two possible targets",
        "Axis 0000   /   Held-out example   /   320 × 320 crop of a full 1024² reconstruction   /   The frozen 0133 encoder supplies every student.",
    )
    centers = [215, 590, 965, 1340]
    region = (slice(256, 576), slice(384, 704))
    original = np.load(SUITE.statistics_directory / "rgb.npy", mmap_mode="r")[0][region].astype(
        np.float32
    )
    teacher = saved(BASE, 0)[region]
    top = (
        ("1    Photo", bytes_view(original), "Original RGB pixels"),
        ("2    Code", code_view(), "3 of 32 channels, false color"),
        ("3    Teacher RGB", bytes_view(teacher), "Full 0133 decodes the code"),
        (
            "Teacher − photo",
            bytes_view(128 + 8 * (teacher - original)),
            "Difference ×8, gray is zero",
        ),
    )
    for x, (heading, picture, note) in zip(centers, top, strict=True):
        label(draw, x, 164, heading, 24, True, INK, "mm")
        image.paste(picture, (x - 160, 198))
        label(draw, x, 550, note, 19, False, TEXT, "mm")
    for x in (403, 778):
        label(draw, x, 358, "→", 36, True, ACCENT, "mm")
    draw.rounded_rectangle((36, 600, 1518, 684), 14, fill="#DDE9F2")
    label(
        draw,
        64,
        627,
        "All four WiTs decode this same code. Only their training targets changed.",
        23,
        True,
    )
    label(
        draw,
        64,
        661,
        "Compare the reconstructions below. The last row shows each difference from the original photo ×8.",
        20,
        False,
        TEXT,
    )
    rows = (
        ("0164", "Photo only", "16 photos"),
        ("0165", "Teacher RGB only", "16 teacher renders"),
        ("0166", "50 / 50 mix", "8 photos  +  8 renders"),
        ("0167", "Mix + features", "Same mix  +  early feature loss"),
    )
    for x, (name, title, targets) in zip(centers, rows, strict=True):
        label(draw, x, 730, title, 23, True, ACCENT if name == "0165" else INK, "mm")
        label(draw, x, 767, targets, 19, False, TEXT, "mm")
        result = saved(name, 0)[region]
        image.paste(bytes_view(result), (x - 160, 798))
        image.paste(bytes_view(128 + 8 * (result - original)), (x - 160, 1125))
        stats = read(directory(name) / "benchmark" / "metrics.json")["quality"]
        label(
            draw, x, 1481, f"{name}   ·   {stats['patch_fid']:.4f} patch FID", 21, True, INK, "mm"
        )
    label(
        draw,
        776,
        1532,
        "Scores use all 1,000 Axis photos as ground truth. Lower is better. All students trained for 22,216 updates.",
        20,
        False,
        TEXT,
        "mm",
    )
    save(image, "photo-vs-teacher")


if __name__ == "__main__":
    chart()
