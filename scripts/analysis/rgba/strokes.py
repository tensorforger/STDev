"""Audit small foreground structures and their false positives on the fixed RGBA roundtrips."""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from compare import ACCENT, BACKGROUND, DATA, DESTINATION, EXAMPLES, INK, MUTED, folder, font

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "strokes"
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
LEVELS = (26, 128)
PATCH = 64
SCALE = 4


def thin(mask: np.ndarray) -> np.ndarray:
    """Return foreground outside a three-pixel cross opening on a [H,W] binary byte mask."""
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, CROSS, borderType=cv2.BORDER_REPLICATE)
    return mask - opened


def counts(alpha: np.ndarray, predicted: np.ndarray, threshold: int) -> np.ndarray:
    """[H,W] opacity bytes to sufficient counts of thin coverage, position and overall support."""
    truth = (alpha >= threshold).astype(np.uint8)
    guess = (predicted >= threshold).astype(np.uint8)
    feature = thin(truth)
    output = thin(guess)
    return np.array(
        [
            cv2.countNonZero(x)
            for x in (
                feature,
                output,
                feature & guess,
                feature & output,
                truth | guess,
                truth & guess,
                truth,
                (1 - truth) & guess,
            )
        ],
        dtype=np.int64,
    )


def ratios(total: np.ndarray) -> dict:
    """Summarize pooled counts. A zero denominator has no defined ratio."""
    positive, detected, covered, hits, union, intersection, area, false = map(int, total)
    return dict(
        pixels=positive,
        predicted=detected,
        area=area,
        recall=covered / positive if positive else None,
        thin_dice=2 * hits / (positive + detected) if positive + detected else None,
        iou=intersection / union if union else None,
        extra_per_foreground=false / area if area else None,
    )


def measure(name: str, truth: np.ndarray, kinds: np.ndarray) -> dict:
    """Accumulate aligned subject-level counts from [N,2,256,256] byte opacity."""
    path = folder(name)
    settings = json.loads((path / "metrics.json").read_text())["settings"]
    saved = OUT / f"{name}.json"
    matrix = OUT / f"{name}.npy"
    if saved.is_file() and matrix.is_file():
        record = json.loads(saved.read_text())
        if record["settings"] == settings:
            return record
    predicted = np.load(path / "roundtrips.npy", mmap_mode="r")[..., 3].reshape(truth.shape)
    rows = np.empty((len(kinds), 2, len(LEVELS), 8), dtype=np.int64)
    for i in range(len(kinds)):
        for view in range(2):
            target = np.ascontiguousarray(truth[i, view])
            guess = np.ascontiguousarray(predicted[i, view])
            for t, level in enumerate(LEVELS):
                rows[i, view, t] = counts(target, guess, level)
    groups = {
        "native": np.arange(len(kinds)) < 1024,
        **{kind: kinds == kind for kind in sorted(set(kinds))},
    }
    results = {}
    for group, mask in groups.items():
        local = rows[mask]
        results[group] = {}
        for t, level in enumerate(LEVELS):
            by_view = local[:, :, t].sum(0)
            results[group][str(level)] = {
                "all": ratios(by_view.sum(0)),
                "fit": ratios(by_view[0]),
                "detail": ratios(by_view[1]),
            }
    if name == "oracle":
        assert np.array_equal(truth, predicted)
        assert results["text"]["128"]["all"]["thin_dice"] == 1
    record = dict(settings=settings, levels=LEVELS, groups=results)
    np.save(matrix, rows)
    saved.write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


def region(alpha: np.ndarray) -> tuple[slice, slice]:
    """Select the [64,64] crop with the most fine support from [256,256] reference opacity only."""
    amount = thin((alpha >= 128).astype(np.uint8)).astype(np.int32) * 2 + thin(
        (alpha >= 26).astype(np.uint8)
    )
    integral = cv2.integral(amount.astype(np.uint8))
    p = PATCH
    summed = integral[p:, p:] - integral[:-p, p:] - integral[p:, :-p] + integral[:-p, :-p]
    row, column = np.unravel_index(np.argmax(summed), summed.shape)
    return slice(row, row + p), slice(column, column + p)


def sheet(names: list[str], truth: np.ndarray, tag: str) -> None:
    """Make a nearest-neighbor comparison of the same selected [H,W] matte in every column."""
    examples = [
        EXAMPLES[2],
        ("Text", 468, 1),
        EXAMPLES[1],
        ("Fur", 1106, 1),
        EXAMPLES[5],
        EXAMPLES[6],
    ]
    data = {
        "Source": truth,
        **{
            name: np.load(folder(name) / "roundtrips.npy", mmap_mode="r")[..., 3].reshape(
                truth.shape
            )
            for name in names
        },
    }
    size = PATCH * SCALE
    left, top = 148, 142
    canvas = Image.new(
        "RGB",
        (left + len(data) * (size + 8) + 20, top + len(examples) * (size + 8) + 24),
        BACKGROUND,
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 16), "AR10   /   Thin strokes and edges", font=font(28, True), fill=INK)
    draw.text(
        (25, 60),
        "Opacity at 4× magnification. Every crop is selected from the source alone.",
        font=font(18),
        fill=MUTED,
    )
    for column, title in enumerate(data):
        draw.text(
            (left + column * (size + 8), top - 36),
            title if column == 0 else title.upper(),
            font=font(21, True),
            fill=ACCENT,
        )
    for row, (label, index, view) in enumerate(examples):
        selection = region(truth[index, view])
        y = top + row * (size + 8)
        draw.text((18, y + 42), label, font=font(18, True), fill=INK)
        draw.text((18, y + 76), f"{index}  /  {view}", font=font(15), fill=MUTED)
        draw.text(
            (18, y + 102),
            f"x {selection[1].start}  y {selection[0].start}",
            font=font(15),
            fill=MUTED,
        )
        for column, images in enumerate(data.values()):
            patch = Image.fromarray(images[index, view][selection]).resize(
                (size, size), Image.Resampling.NEAREST
            )
            canvas.paste(patch, (left + column * (size + 8), y))
    DESTINATION.mkdir(exist_ok=True, parents=True)
    canvas.save(DESTINATION / f"{tag}-strokes.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--tag")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    truth = np.load(DATA / "rgba.npy", mmap_mode="r")[..., 3]
    kinds = np.array(
        [row["kind"] for row in json.loads((DATA / "manifest.json").read_text())["assets"]]
    )
    assert truth.shape == (len(kinds), 2, 256, 256)
    print(
        "model  thin recall, thin Dice, IoU, extra area / source at 50% on text and 10% on fur",
        flush=True,
    )
    for name in args.names:
        assert re.fullmatch(r"[0-9]{4}|ming|oracle", name)
        record = measure(name, truth, kinds)
        groups = [
            record["groups"][key][level]["all"] for key, level in [("text", "128"), ("fur", "26")]
        ]
        print(
            name,
            *[
                round(row[metric], 5)
                for row in groups
                for metric in ("recall", "thin_dice", "iou", "extra_per_foreground")
            ],
            flush=True,
        )
    if args.tag:
        assert re.fullmatch(r"[a-z0-9_-]+", args.tag)
        sheet([name for name in args.names if name != "oracle"], truth, args.tag)


if __name__ == "__main__":
    main()
