"""Measure phase-locked alpha leakage far from any real transition or image border."""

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
from compare import ACCENT, BACKGROUND, DATA, DESTINATION, INK, MUTED, folder, font

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "flat"
NATIVE = 1024
MARGIN = 16
STEP = 8
SITES = 256 // STEP


def select(alpha: np.ndarray, level: int) -> np.ndarray:
    """[256,256] byte opacity to valid complete 8×8 cells with a 16-pixel constant surround."""
    support = (alpha == level).astype(np.uint8)
    width = 2 * MARGIN + 1
    region = cv2.erode(
        support,
        np.ones((width, width), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return region.reshape(SITES, STEP, SITES, STEP).min((1, 3)).astype(bool)


def summarize(records: list[tuple[np.ndarray, np.ndarray, int]]) -> dict:
    """Pool equal-sized complete cells for leakage means and coherent phase differences."""
    total = sum(x[2] for x in records)
    leakage = sum(x[0] for x in records) / total
    errors = sum(x[1] for x in records) / total
    profiles = np.stack([x[0] / x[2] for x in records if x[2] > 0])
    individual = profiles.std((1, 2))
    peak = np.unravel_index(leakage.argmax(), leakage.shape)
    low = np.unravel_index(leakage.argmin(), leakage.shape)
    return dict(
        cells=total,
        subjects=len(profiles),
        mean=float(leakage.mean()),
        nonzero=float(errors.mean()),
        minimum=float(leakage.min()),
        maximum=float(leakage.max()),
        coherent=float(leakage.std()),
        median_individual=float(np.median(individual)),
        extreme_gap_se=float(
            np.std(profiles[:, peak[0], peak[1]] - profiles[:, low[0], low[1]], ddof=1)
            / np.sqrt(len(profiles))
        ),
        level=leakage.tolist(),
        fraction=errors.tolist(),
    )


def measure(name: str, areas: dict[int, list[np.ndarray]]) -> dict:
    path = folder(name)
    file = OUT / (name + ".json")
    metadata = json.loads((path / "metrics.json").read_text())["settings"]
    if file.exists():
        record = json.loads(file.read_text())
        if record["settings"] == metadata:
            return record
    guess = np.load(path / "roundtrips.npy", mmap_mode="c")[: NATIVE * 2, ..., 3]
    assert guess.shape == (NATIVE * 2, 256, 256)
    result = dict(settings=metadata)
    for level, group in ((0, "empty"), (255, "solid")):
        records = []
        for i in range(NATIVE):
            masks = areas[level][2 * i : 2 * i + 2]
            blocks = (
                guess[2 * i : 2 * i + 2]
                .reshape(2, SITES, STEP, SITES, STEP)
                .transpose(0, 1, 3, 2, 4)
            )
            cells = blocks[np.asarray(masks)]
            leak = cells if level == 0 else 255 - cells
            records.append((leak.sum(0, dtype=np.float64), (leak > 0).sum(0), len(cells)))
        result[group] = summarize(records)
    file.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def heatmap(reports: dict, tag: str) -> None:
    """Display mean error on a fixed scale with one square per subpixel phase."""
    width = 298
    top = 145
    cell = 30
    canvas = Image.new("RGB", (len(reports) * width + 66, top + 770), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 20), "AR10   /   Repeating opacity errors", font=font(27, True), fill=INK)
    draw.text(
        (28, 63),
        "Each square is one pixel position in an 8 × 8 tile. All tiles have a 16 px flat margin.",
        font=font(17),
        fill=MUTED,
    )
    for i, (name, report) in enumerate(reports.items()):
        x = 34 + i * width
        draw.text((x, top - 39), name.upper(), fill=ACCENT, font=font(20, True))
        for j, key in enumerate(("empty", "solid")):
            area = report[key]
            y = top + j * 350
            label = "Empty" if key == "empty" else "Opaque"
            draw.text(
                (x, y),
                label + "   /   " + f"{area['mean']:.3f} mean",
                fill=INK,
                font=font(16, True),
            )
            for row, values in enumerate(area["level"]):
                for col, value in enumerate(values):
                    ratio = min(1.0, value)
                    rgb = (int(23 + 115 * ratio), int(45 + 185 * ratio), int(69 + 136 * ratio))
                    px = x + col * cell
                    py = y + 34 + row * cell
                    draw.rectangle((px, py, px + cell - 2, py + cell - 2), fill=rgb)
            draw.text(
                (x, y + 285),
                f"Min {area['minimum']:.3f}    max {area['maximum']:.3f}",
                font=font(16),
                fill=MUTED,
            )
            draw.text(
                (x, y + 310), f"Phase SD {area['coherent']:.3f} levels", font=font(16), fill=MUTED
            )
    y = canvas.height - 48
    for i in range(101):
        draw.line(
            (36 + i * 2, y, 36 + i * 2, y + 18),
            fill=(int(23 + 1.15 * i), int(45 + 1.85 * i), int(69 + 1.36 * i)),
            width=2,
        )
    draw.text(
        (260, y - 3),
        "Mean absolute error in 8-bit levels from 0 to 1 (brighter). Values above 1 are clipped for display.",
        font=font(16),
        fill=INK,
    )
    canvas.save(DESTINATION / (tag + "-flat.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--tag")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    pixels = np.load(DATA / "rgba.npy", mmap_mode="c")[:NATIVE].reshape(-1, 256, 256, 4)
    areas = {level: [select(image[..., 3], level) for image in pixels] for level in (0, 255)}
    records = {}
    for name in args.names:
        assert re.fullmatch(r"[0-9]{4}|ming|oracle", name)
        records[name] = measure(name, areas)
        for group in ("empty", "solid"):
            print(
                name,
                group,
                {
                    k: round(v, 5)
                    for k, v in records[name][group].items()
                    if isinstance(v, (int, float))
                },
                flush=True,
            )
    if args.tag:
        assert re.fullmatch(r"[a-z0-9_-]+", args.tag)
        heatmap(records, args.tag)


if __name__ == "__main__":
    main()
