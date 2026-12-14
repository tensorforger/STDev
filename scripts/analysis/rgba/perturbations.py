"""Plot the response to known latent perturbations at the same scale for each model."""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from compare import ACCENT, BACKGROUND, DESTINATION, INK, MUTED, font

INPUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "response"
CATEGORIES = ("text", "art", "cutout", "soft", "fur", "glass", "photo")
SIDE = 256


def display(image: np.ndarray, matte: bool) -> np.ndarray:
    """[H,W,4] straight RGBA in [0,1] to [H,W,3] opacity or composite floats."""
    a = image[:, :, 3:]
    if matte:
        return np.repeat(a, 3, axis=-1)
    if np.all(a == 1):
        return image[:, :, :3]
    background = np.array([36, 66, 103], np.float32) / 255
    return image[:, :, :3] * a + (1 - a) * background


def tile(values: np.ndarray) -> Image.Image:
    image = Image.fromarray(np.rint(values.clip(0, 1) * 255).astype(np.uint8))
    return image if image.width == SIDE else image.resize((SIDE, SIDE), Image.Resampling.NEAREST)


def sheet(names: list[str], tag: str, kind: str, matte: bool, tiny: bool) -> None:
    path = INPUT / ("test" if tiny else "full")
    index = CATEGORIES.index(kind)
    keys = ("source", "clean", "noise_2", "noise_10", "noise_20", "noise_50", "hidden_random")
    labels = ("Input", "Roundtrip", "2%", "10%", "20%", "50%", "Hidden color")
    mode = "Opacity" if matte else "Composite"
    if tiny:
        mode += " (test)"
    x0 = 131
    y0 = 136
    delta = SIDE + 9
    height = (SIDE + 7) * 2 + 22
    sheet = Image.new(
        "RGB", (x0 + len(keys) * delta + 17, y0 + len(names) * height + 54), BACKGROUND
    )
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (24, 16),
        f"AR10   /   {kind.capitalize()}    ·    {mode} response",
        font=font(29, True),
        fill=INK,
    )
    draw.text(
        (24, 60),
        "The lower strip shows 8× absolute change from the clean roundtrip. Its first tile shows reconstruction error.",
        font=font(19),
        fill=MUTED,
    )
    for i, label in enumerate(labels):
        draw.text(
            (x0 + i * delta + SIDE // 2, 108),
            label,
            font=font(20, True),
            fill=ACCENT if i > 1 else INK,
            anchor="mm",
        )
    reference = None
    for j, name in enumerate(names):
        assert re.fullmatch(r"[0-9]{4}|ming|full", name)
        with np.load(path / (name + ".npz"), allow_pickle=False) as arrays:
            current = {k: arrays[k][index].astype(np.float32) for k in keys}
        if reference is None:
            reference = current["source"]
        assert np.array_equal(current["source"], reference)
        row = y0 + j * height
        draw.text((22, row + 10), name.upper(), font=font(22, True), fill=ACCENT)
        draw.text((22, row + delta + 6), "×8", font=font(21), fill=MUTED)
        clean = display(current["clean"], matte)
        for i, k in enumerate(keys):
            shown = display(current[k], matte)
            x = x0 + i * delta
            sheet.paste(tile(shown), (x, row))
            if k != "clean":
                sheet.paste(tile(abs(shown - clean) * 8), (x, row + SIDE + 7))
            else:
                draw.text(
                    (x + SIDE // 2, row + SIDE + 82),
                    "No change",
                    font=font(17),
                    fill=MUTED,
                    anchor="mm",
                )
                info = json.loads((path / (name + ".json")).read_text())["metrics"]["noise_10"]
                group = "aim_transparent" if kind == "glass" else kind
                value = info[group]["alpha_change" if matte else "composite_change"]
                draw.text(
                    (x + SIDE // 2, row + SIDE + 147),
                    "Group MAE at 10%" if matte else "Group MAE on black / white",
                    font=font(16),
                    fill=MUTED,
                    anchor="mm",
                )
                draw.text(
                    (x + SIDE // 2, row + SIDE + 182),
                    f"{value:.5f}",
                    font=font(22, True),
                    fill=INK,
                    anchor="mm",
                )
    draw.text(
        (24, sheet.height - 44),
        "Noise uses each channel’s training-set standard deviation. Hidden color replaces only fully transparent RGB with random values.",
        font=font(18),
        fill=MUTED,
    )
    destination = DESTINATION / "response"
    destination.mkdir(parents=True, exist_ok=True)
    file = destination / (tag + "-" + kind + "-" + mode.lower() + ".png")
    sheet.save(file)
    print(file, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--kind", nargs="+", choices=CATEGORIES, default=["text", "soft", "fur"])
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    assert re.fullmatch(r"[a-z0-9_-]+", args.tag)
    for kind in args.kind:
        for matte in (False, True):
            if (matte and kind == "photo") or (not matte and kind in ("fur", "glass")):
                continue
            sheet(args.names, args.tag, kind, matte, args.test)


if __name__ == "__main__":
    main()
