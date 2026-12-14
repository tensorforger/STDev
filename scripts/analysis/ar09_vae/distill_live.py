"""Plot measured latency and fidelity of student previews at four denoising stages."""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, ROOT
from distill_panels import ACCENT, INK, NAMES, TEXT, label, page, save
from distill_preview import STAGES
from response_controls import read

LINEAR = {"1": "Linear 1×1", "3": "Linear 3×3"}
LABELS = {**LINEAR, **NAMES}


def preview(name: str) -> dict:
    if name in LINEAR:
        data = read(ROOT / "linear" / f"{name}_scores.json")
        return dict(
            stages={k: dict(thumbnail=v["4"], full=v["1"]) for k, v in data["stages"].items()},
            times=dict(raw=data["times"]["1"]),
        )
    return read(ROOT / "preview" / name / "metrics.json")


def image(name: str, stage: int, index: int) -> Image.Image:
    file = f"{stage:02d}_examples.npy"
    path = ROOT / "linear" / f"{name}_{file}" if name in LINEAR else ROOT / "preview" / name / file
    pixels = np.load(path, mmap_mode="r")
    assert pixels.shape == (4, 1024, 1024, 3)
    return Image.fromarray(pixels[index])


def progression(tag: str, names: list[str], index: int) -> None:
    height = 260 + len(names) * 277
    canvas, draw = page(
        1634,
        height,
        f"Live 2× preview on Axis {index:04d}",
        "Same 0133 Steppe trajectory  /  Estimated clean image at each step  /  Box-filtered 256² preview and native 1:1 detail",
    )
    for x, head in enumerate(["Step 1", "Step 5", "Step 15", "Step 30", "Step 30 crop"]):
        label(draw, 383 + x * 274, 149, head, 21, True, TEXT, "mm")
    for i, name in enumerate(names):
        y = 184 + 277 * i
        row = preview(name)
        label(
            draw,
            38,
            y + 74,
            name if name not in LINEAR else "Control",
            23,
            True,
            ACCENT if name == BASE else INK,
        )
        label(draw, 38, y + 118, LABELS[name], 18, False, TEXT)
        label(draw, 38, y + 158, f"{row['times']['raw']['mean']:.2f} ms", 19, True, TEXT)
        for column, stage in enumerate(STAGES):
            full = image(name, stage, index)
            canvas.paste(full.resize((256, 256), Image.Resampling.BOX), (255 + column * 274, y))
        left, top = [(400, 218), (338, 320), (420, 269), (313, 313)][index]
        canvas.paste(full.crop((left, top, left + 256, top + 256)), (255 + 4 * 274, y))
    label(
        draw,
        38,
        height - 41,
        "Times come from the separate live preview test. Eager 1024² decode only, batch one on RTX 5090. No sharpening or exposure adjustment.",
        18,
        False,
        TEXT,
    )
    save(canvas, tag + f"-preview-{index:04d}")


def quality(tag: str, names: list[str]) -> None:
    height = 350 + len(names) * 62
    canvas, draw = page(
        1590,
        height,
        "How close are live previews to the full decoder?",
        "64 Axis images  /  Same 0133 Steppe predictions  /  Agreement with the full decoder in dB  /  Higher is better",
    )
    for left, right, name in (
        (36, 345, "Decoder"),
        (352, 724, "1024² decode time, ms"),
        (731, 1352, "256² preview PSNR by step"),
        (1361, 1551, "1024² PSNR"),
    ):
        draw.rounded_rectangle((left, 129, right, 177), 9, fill="#DDE9F2")
        label(draw, (left + right) / 2, 153, name, 20, True, INK, "mm")
    columns = (414, 532, 648, 804, 961, 1120, 1275, 1456)
    for x, text in zip(
        columns, ("Eager", "P95", "Graph", "1", "5", "15", "30", "Step 30"), strict=True
    ):
        label(draw, x, 206, text, 18, True, TEXT, "mm")
    for i, name in enumerate(names):
        y = 252 + 62 * i
        if not i % 2:
            draw.rectangle((36, y - 28, 1551, y + 28), fill="#EAF0F5")
        label(
            draw,
            49,
            y,
            name if name not in LINEAR else "Fit",
            20,
            True,
            ACCENT if name == BASE else INK,
        )
        label(draw, 122, y, LABELS[name], 18, False, TEXT)
        data = preview(name)
        times = data["times"]
        fields = [times["raw"]["mean"], times["raw"]["p95"], times.get("replay", {}).get("mean")]
        if name == BASE:
            fields.extend([None] * 5)
        else:
            fields.extend(
                [float(np.mean(data["stages"][str(step)]["thumbnail"])) for step in STAGES]
            )
            fields.append(float(np.mean(data["stages"]["30"]["full"])))
        for x, v in zip(columns, fields, strict=True):
            label(
                draw,
                x,
                y,
                "—" if v is None else f"{v:.2f}",
                21,
                x == 1275,
                ACCENT if x == 1275 else INK,
                "mm",
            )
    label(
        draw,
        39,
        height - 94,
        "Timings from the separate live preview test on RTX 5090. Both eager and CUDA graph times exclude sampling and display.",
        18,
        False,
        TEXT,
    )
    label(
        draw,
        39,
        height - 52,
        "PSNR compares area averages of the same 1024² image pair, including at step 1. This measures agreement with 0133 at that point in sampling.",
        17,
        False,
        TEXT,
    )
    save(canvas, tag + "-preview-scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("models", nargs="+", choices=list(LABELS))
    parser.add_argument("--images", nargs="+", type=int, default=[0, 3])
    args = parser.parse_args()
    assert args.models[0] == BASE
    quality(args.tag, args.models)
    for index in args.images:
        progression(args.tag, args.models, index)
