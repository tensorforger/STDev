"""Illustrate the measured seam frequency on fixed, matched generated samples."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from common import DISPLAY, IMAGES, RESULTS, VAE_NAMES, VALIDATION
from edges import line_scores


def line_excess(images: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """RGB bytes [N,128,128,3] to per-image difference of jump rates and eligible counts."""
    values = []
    for start in range(0, len(images), 128):
        batch = torch.from_numpy(np.array(images[start : start + 128], copy=True)).float()
        boundary = line_scores(batch, 0)
        control = (line_scores(batch, 4) + line_scores(batch, -4)) / 2
        values.append(torch.stack([boundary, control]))
    counts = torch.cat(values, dim=1)
    rates = counts[:, :, 1] / counts[:, :, 0].clamp_min(1)
    return 100 * (rates[0] - rates[1]), counts[:, :, 0].amin(0)


def main() -> None:
    title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 25)
    label_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    body_font = ImageFont.truetype("DejaVuSans.ttf", 16)
    small_font = ImageFont.truetype("DejaVuSans.ttf", 14)
    dark = "#192E46"
    muted = "#47617C"
    tile = 256
    left, top = 213, 158
    step = 276
    padding = 16
    canvas = Image.new("RGB", (left + step * 5, top + (tile + 53) * 4 + 75), "#F5F7FA")
    pen = ImageDraw.Draw(canvas)
    pen.text((padding, 14), "Color jumps in 30-minute DiT generations", font=title_font, fill=dark)
    pen.text(
        (padding, 53),
        "Columns use the same noise seed and requested class across VAEs. "
        "Samples are selected by 0022’s excess color jumps at eight-pixel boundaries.",
        font=body_font,
        fill=muted,
    )
    pen.text(
        (padding, 79),
        "Only 0022 images with at least 100 smooth segments in both groups qualify. "
        "Column labels give percentiles within that subset. Original pixels shown at 2×.",
        font=body_font,
        fill=muted,
    )
    names = json.loads((VALIDATION / "manifest.json").read_text())["classes"]
    stats = json.loads((RESULTS / "edges.json").read_text())
    images = {name: np.load(RESULTS / name / "samples.npy", mmap_mode="r") for name in VAE_NAMES}
    labels = np.load(RESULTS / "0022" / "labels.npy")
    scores = {name: line_excess(batch) for name, batch in images.items()}
    difference, total = scores["0022"]
    eligible = torch.where(total >= 100)[0]
    order = eligible[difference[eligible].argsort()]
    percentiles = [10, 50, 75, 90, 99]
    indices = [int(order[round((len(order) - 1) * level / 100)]) for level in percentiles]
    print("Eligible", len(eligible), "of", len(labels), "matched indices", indices)
    for col, (level, sample) in enumerate(zip(percentiles, indices, strict=True)):
        x = left + col * step
        pen.text(
            (x + tile / 2, 115), f"{level}th percentile", font=label_font, fill=dark, anchor="mm"
        )
        pen.text(
            (x + tile / 2, 141),
            f"{names[labels[sample]]}   ·   #{sample}",
            font=small_font,
            fill=muted,
            anchor="mm",
        )
    for row, name in enumerate(VAE_NAMES):
        assert np.array_equal(labels, np.load(RESULTS / name / "labels.npy"))
        y = top + row * (tile + 53)
        base, _, variant = DISPLAY[name].partition(" · ")
        pen.text((padding, y + 69), base, font=title_font, fill=dark)
        pen.text((padding, y + 104), variant or "Full reference", font=body_font, fill=muted)
        pen.text((padding, y + 146), "All images", font=small_font, fill=muted)
        pen.text(
            (padding, y + 168), f"{100 * stats[name]['excess']:+.2f} pp", font=label_font, fill=dark
        )
        for col, sample in enumerate(indices):
            x = left + col * step
            image = Image.fromarray(images[name][sample]).resize(
                (tile, tile), Image.Resampling.NEAREST
            )
            canvas.paste(image, (x, y))
            rate, count = scores[name]
            text = f"{rate[sample]:+.1f} pp" if count[sample] >= 100 else "Too few smooth segments"
            pen.text((x + tile / 2, y + tile + 18), text, font=small_font, fill=muted, anchor="mm")
    pen.text(
        (padding, canvas.height - 61),
        "Jump excess (pp) is the percentage of smooth segments with an RGB step of 4/255 or more at multiples of eight, minus the midpoint percentage.",
        font=body_font,
        fill=dark,
    )
    pen.text(
        (padding, canvas.height - 33),
        "Individual examples can include natural edges. The row summaries use all 3,925 generations per VAE. Real validation images give +0.76 pp.",
        font=body_font,
        fill=muted,
    )
    canvas.save(IMAGES / "dit-seams.png")


if __name__ == "__main__":
    main()
