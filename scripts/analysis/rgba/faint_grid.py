"""Plot fixed details from layers with faint interiors on an amplified opacity scale."""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from compare import ACCENT, BACKGROUND, DATA, DESTINATION, INK, MUTED, folder, font
from endpoints import MODES, dark_region, output_levels

EXAMPLES = (19, 33, 57, 237, 70)
SIDE = 120
TILE = 240


def crop(source: np.ndarray) -> tuple[int, int, int]:
    """Return view, row and column of a 120² crop selected using only [2,256,256] reference opacity."""
    cells = []
    for frame in source:
        stencil = np.ones((9, 9), dtype=np.uint8)
        valid = (cv2.erode(frame, stencil) > 0) & (cv2.dilate(frame, stencil) <= 4)
        matrix = cv2.integral(valid.astype(np.uint8))
        cells.append(
            matrix[SIDE:, SIDE:]
            + matrix[:-SIDE, :-SIDE]
            - matrix[SIDE:, :-SIDE]
            - matrix[:-SIDE, SIDE:]
        )
    index = np.unravel_index(np.argmax(cells), np.asarray(cells).shape)
    assert np.asarray(cells)[index] > 0
    return tuple(map(int, index))


def amplified(alpha: np.ndarray, row: int, col: int) -> Image.Image:
    """[H,W] reference or output bytes to a nearest-neighbor grayscale crop with fixed gain."""
    data = alpha[row : row + SIDE, col : col + SIDE].astype(np.int32)
    return Image.fromarray(np.minimum(255, 32 * data).astype(np.uint8)).resize(
        (TILE, TILE), Image.Resampling.NEAREST
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--adjust", action="store_true")
    args = parser.parse_args()
    assert re.fullmatch(r"[a-z0-9_-]+", args.tag)
    assert all(re.fullmatch(r"[0-9]{4}|ming|oracle", n) for n in args.names)
    truth = np.load(DATA / "rgba.npy", mmap_mode="r")[..., 3]
    modes = ["recorded"] * len(args.names)
    headers = ["Input"] + [n.upper() for n in args.names]
    if args.adjust:
        assert len(args.names) == 1
        modes = list(MODES)
        args.names = args.names * len(modes)
        headers += ["Drop 1", "Stretch 4–251", "Local mean"]
    models = {
        n: np.load(folder(n) / "roundtrips.npy", mmap_mode="r")[..., 3].reshape(truth.shape)
        for n in set(args.names)
    }
    step = TILE + 12
    sheet = Image.new("RGB", (len(headers) * step + 100, len(EXAMPLES) * step + 166), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((28, 20), "AR10    /    Very faint opacity", font=font(27, True), fill=INK)
    draw.text(
        (28, 66),
        "Opacity amplified 32×. White starts at 8 of 255. Each pixel is shown twice its original size.",
        font=font(17),
        fill=MUTED,
    )
    for i, header in enumerate(headers):
        draw.text((84 + i * step, 109), header, font=font(20, True), fill=ACCENT if i == 0 else INK)
    for j, key in enumerate(EXAMPLES):
        view, row, col = crop(truth[key])
        reference = truth[key, view]
        y = 146 + j * step
        draw.text((19, y + 108), str(key).zfill(4), font=font(17), fill=MUTED)
        sheet.paste(amplified(reference, row, col), (84, y))
        for i, (name, mode) in enumerate(zip(args.names, modes, strict=True), start=1):
            values = models[name][key, view]
            changed = output_levels(values, dark_region(values), mode)
            sheet.paste(amplified(changed, row, col), (84 + i * step, y))
    DESTINATION.mkdir(exist_ok=True, parents=True)
    sheet.save(DESTINATION / f"{args.tag}-faint.png")


if __name__ == "__main__":
    main()
