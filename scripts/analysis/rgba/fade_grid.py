"""Show the same real details during an opacity fade, scaling coverage for visibility."""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from compare import ACCENT, BACKGROUND, DESTINATION, INK, MUTED, font
from fades import LEVELS, OUT
from robustness import CATEGORIES, corpus

SIZE = 112
TILE = SIZE * 2
GROUPS = ("Type", "Artwork", "Cutout", "Soft", "Fur", "AIM")
MODES = {
    "plain": "Original",
    "shoulder_125": "b = 1/8",
    "shoulder_03125": "b = 1/32",
    "sine": "Sine",
}


def crop(images: np.ndarray, ids: np.ndarray) -> tuple[int, slice, slice]:
    """Choose one 112² region of high reference opacity variation among [N,H,W] byte layers."""
    choices = []
    for i in ids:
        frame = images[i]
        contrast = cv2.morphologyEx(frame, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(
            np.float32
        )
        score = cv2.integral(np.sqrt(contrast))
        scores = (
            score[SIZE:, SIZE:]
            + score[:-SIZE, :-SIZE]
            - score[SIZE:, :-SIZE]
            - score[:-SIZE, SIZE:]
        )
        y, x = np.unravel_index(scores.argmax(), scores.shape)
        choices.append((scores[y, x], int(i), int(y), int(x)))
    _, i, y, x = max(choices)
    return i, slice(y, y + SIZE), slice(x, x + SIZE)


def load(name: str, device: str, count: int, level: int) -> tuple[dict, np.ndarray]:
    base, _, mode = name.partition("+")
    assert re.fullmatch(r"[0-9]{4}|ming", base) and (mode or "plain") in MODES
    prefix = f"{base}-{mode or 'plain'}-{device}-{count}"
    report = json.loads((OUT / (prefix + ".json")).read_text())
    with np.load(OUT / (prefix + ".npz"), allow_pickle=False) as data:
        assert data["ids"].tolist() == report["settings"]["ids"]
        assert report["settings"]["levels"] == list(LEVELS)
        images = data["alpha"][LEVELS.index(level)]
    return report, images


def show(names: list[str], device: str, count: int, level: int, tag: str) -> None:
    _, held, groups = corpus(False)
    reports = []
    cases = []
    for name in names:
        report, images = load(name, device, count, level)
        if reports:
            assert report["settings"]["source"] == reports[0]["settings"]["source"]
        reports.append(report)
        cases.append(images)
    ids = reports[0]["settings"]["ids"]
    full = held[ids, :, :, 3]
    truth = np.rint(full.astype(np.float32) * level / 255).astype(np.uint8)
    patches = [crop(full, np.flatnonzero(groups[ids] == group)) for group in CATEGORIES[:6]]
    rows = [truth] + cases
    step = TILE + 12
    start = 209
    top = 166
    w = start + len(patches) * step + 24
    h = top + len(rows) * step + 125
    canvas = Image.new("RGB", (w, h), BACKGROUND)
    draw = ImageDraw.Draw(canvas)

    def label(
        x: int,
        y: int,
        text: str,
        size: int = 19,
        color: str = INK,
        bold: bool = False,
        anchor: str = "lm",
    ) -> None:
        draw.text((x, y), text, font=font(size, bold), fill=color, anchor=anchor)

    label(35, 42, "AR10     /     Faded details in real layers", 33, INK, True)
    label(
        36,
        91,
        f"Original alpha multiplied by {level}/255, then rounded to bytes. Display gain {255 / level:.2f}×. White starts at alpha {level}.",
        20,
        MUTED,
    )
    for i, title in enumerate(GROUPS):
        label(start + i * step + TILE // 2, 135, title, 19, ACCENT, True, "mm")
    for row, values in enumerate(rows):
        y = top + row * step
        if row == 0:
            label(34, y + TILE // 2, "Source", 24, ACCENT, True)
        else:
            report = reports[row - 1]
            settings = report["settings"]
            label(34, y + 61, settings["name"].upper(), 22, INK, True)
            if settings["curve"] != "plain":
                label(34, y + 96, MODES[settings["curve"]], 18, MUTED)
            score = report["levels"][str(level)]["native"]
            label(34, y + 138, f"Dice  {score['dice']:.3f}", 18, ACCENT, True)
            label(34, y + 169, f"Recall  {score['recall']:.3f}", 17, MUTED)
        for col, window in enumerate(patches):
            image = np.clip(
                np.rint(values[window].astype(np.float32) * 255 / level), 0, 255
            ).astype(np.uint8)
            tile = Image.fromarray(image).resize((TILE, TILE), Image.Resampling.NEAREST)
            canvas.paste(tile, (start + col * step, y))
    label(
        34,
        h - 79,
        f"Scores average opacity overlap over active native designs (up to {4 * count}). Crops use only source contrast, including fur and AIM for inspection.",
        18,
        MUTED,
    )
    label(
        34,
        h - 40,
        f"Independent diagnostic   ·   {device.upper()}   ·   {reports[0]['settings']['dtype']} posterior means   ·   no HFF   ·   2× pixel display",
        18,
        MUTED,
    )
    DESTINATION.mkdir(exist_ok=True, parents=True)
    canvas.save(DESTINATION / f"{tag}-fade-{level}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--level", type=int, choices=LEVELS, default=4)
    args = parser.parse_args()
    assert re.fullmatch("[a-z0-9_-]+", args.tag)
    cv2.setNumThreads(1)
    show(args.names, args.device, args.count, args.level, args.tag)


if __name__ == "__main__":
    main()
