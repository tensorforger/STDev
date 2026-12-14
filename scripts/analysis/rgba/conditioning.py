"""Show what reading RGB does to opacity when only fully hidden color values change."""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(PHASE / "learnability"))
sys.path.insert(0, str(PHASE))
from compare import ACCENT, BACKGROUND, DATA, DESTINATION, INK, MUTED, composite, font
from cues import extend
from probe import identity, vae_for
from strokes import region

CASES = ((266, 0), (468, 0))
ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba"
HIGHLIGHT = "#f7c97c"
PANEL = "#1c3246"
S = 192
GAP = 12
START = 295
STEP = 4 * (S + GAP) + 12


def inputs() -> tuple[np.ndarray, list[tuple[slice, slice]]]:
    """Get paired [2N,H,W,4] RGBA bytes, changing RGB only where coverage equals zero."""
    layers = np.load(DATA / "rgba.npy", mmap_mode="r")
    images = []
    areas = []
    for index, view in CASES:
        image = layers[index, view]
        alternate = extend(image)
        assert np.array_equal(image[:, :, 3], alternate[:, :, 3])
        assert np.array_equal(composite(image, "white"), composite(alternate, "white"))
        assert np.array_equal(composite(image, "chroma"), composite(alternate, "chroma"))
        assert np.any(image != alternate)
        images.extend((image, alternate))
        areas.append(region(image[:, :, 3]))
    return np.stack(images), areas


@torch.inference_mode()
def measure(name: str, source: np.ndarray, device: str, checkpoint: str) -> tuple[str, np.ndarray]:
    """Decode straight byte [N,H,W,4] to [N,H,W] opacity bytes and return source identity."""
    if name == "ming":
        assert device == "cuda" and checkpoint == "model"
        model, digest = vae_for(name)
    else:
        assert re.fullmatch(r"[0-9]{4}", name)
        run = load_run(PHASE / "runs" / f"run_{name}.py")
        model = run.load(
            checkpoint=checkpoint + ".pt",
            device=device,
            dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        )
        digest = identity(run.directory() / "checkpoints" / (checkpoint + ".pt"))
    x = torch.from_numpy(source).to(device).permute(0, 3, 1, 2).float() / 255
    alpha = model.decode(model.encode(x))[:, 3]
    assert alpha.isfinite().all()
    return digest, alpha.clamp(0, 1).mul(255).round().byte().cpu().numpy()


def paste(sheet: Image.Image, x: int, y: int, values: np.ndarray) -> None:
    """Place a magnified 64×64 crop with original byte values and no interpolation."""
    sheet.paste(Image.fromarray(values).resize((S, S), Image.Resampling.NEAREST), (x, y))


def draw(names: list[str], labels: dict[str, str], device: str, checkpoint: str, tag: str) -> None:
    source, areas = inputs()
    header = 425
    height = header + (S + GAP) * len(names) + 100
    sheet = Image.new("RGB", (START + STEP * len(CASES) + 16, height), BACKGROUND)
    brush = ImageDraw.Draw(sheet)
    brush.text(
        (28, 20), "AR10    /    Does hidden color change the matte?", font=font(35, True), fill=INK
    )
    brush.text(
        (30, 77),
        "Both inputs render identically. Only fully transparent RGB values change from gray to the nearest visible foreground color.",
        font=font(21),
        fill=MUTED,
    )
    brush.text((28, 164), "Same source", font=font(24, True), fill=ACCENT)
    brush.text((28, 210), "64 × 64 px at 3×", font=font(18), fill=INK)
    brush.text((28, 252), "White means opaque", font=font(17), fill=MUTED)
    brush.text((28, 285), "Black means clear", font=font(17), fill=MUTED)
    brush.text((28, 382), "Opacity output", font=font(20, True), fill=ACCENT)
    for i, area in enumerate(areas):
        start = START + i * STEP
        original = source[2 * i][area]
        changed = source[2 * i + 1][area]
        for j, (label, item) in enumerate(
            zip(
                ("Visible image", "Gray fill RGB", "Extended RGB", "True opacity"),
                (
                    composite(original, "chroma"),
                    original[:, :, :3],
                    changed[:, :, :3],
                    original[:, :, 3],
                ),
                strict=True,
            )
        ):
            x = start + j * (S + GAP)
            brush.text((x, 127), label, font=font(18, True), fill=INK)
            paste(sheet, x, 162, item)
        for j, label in enumerate(
            ("Gray fill", "Extended fill", "Difference ×4", "Error on extend")
        ):
            brush.text(
                (start + j * (S + GAP), 382),
                label,
                font=font(18, True),
                fill=HIGHLIGHT if j == 2 else ACCENT,
            )
    rows = []
    for k, name in enumerate(names):
        digest, output = measure(name, source, device, checkpoint)
        y = header + k * (S + GAP)
        brush.rounded_rectangle((24, y, START - 15, y + S - 1), radius=10, fill=PANEL)
        brush.text((40, y + 17), name.upper(), font=font(24, True), fill=INK)
        brush.text((40, y + 56), labels.get(name, ""), font=font(18), fill=ACCENT)
        row = dict(name=name, weights=digest, cases=[])
        test = ROOT / "cues" / (name + ".json")
        if checkpoint == "model" and not test.exists():
            brush.text((40, y + 116), "30 minutes", font=font(19), fill=MUTED)
        elif checkpoint == "model":
            scores = json.loads(test.read_text())
            assert scores["weights"] == digest
            a, b = (scores["results"][key]["mae"] for key in ("original", "extend"))
            brush.text((40, y + 102), "384 text views · MAE", font=font(16), fill=MUTED)
            brush.text(
                (40, y + 132),
                f"{a:.4f} → {b:.4f}",
                font=font(20, True),
                fill=HIGHLIGHT if b - a > 0.001 else INK,
            )
        else:
            brush.text((40, y + 116), "8,192 updates", font=font(19), fill=MUTED)
        for i, area in enumerate(areas):
            start = START + i * STEP
            a, b = output[2 * i][area], output[2 * i + 1][area]
            change = np.abs(a.astype(np.int16) - b)
            loss = np.abs(b.astype(np.int16) - source[2 * i][area][:, :, 3])
            for j, item in enumerate(
                (a, b, np.minimum(change * 4, 255).astype(np.uint8), loss.astype(np.uint8))
            ):
                paste(sheet, start + j * (S + GAP), y, item)
            row["cases"].append(
                dict(
                    id=CASES[i][0],
                    view=CASES[i][1],
                    x=int(area[1].start),
                    y=int(area[0].start),
                    change=float(change.mean() / 255),
                    mae=float(loss.mean() / 255),
                )
            )
        rows.append(row)
        print(name, row["cases"], flush=True)
    label = "CPU FP32" if device == "cpu" else "GPU bf16"
    brush.text(
        (29, height - 79),
        f"Illustrations from fitted text {CASES[0][0]} and {CASES[1][0]}   •   {label} posterior means   •   Patches selected using the target alpha alone",
        font=font(18),
        fill=MUTED,
    )
    note = (
        "Aggregate MAE uses GPU bf16 on all 384 fitted text views. "
        if checkpoint == "model"
        else ""
    )
    brush.text(
        (29, height - 44),
        note
        + "Error on extend is absolute opacity error. The difference column magnifies only the change between predictions.",
        font=font(18),
        fill=MUTED,
    )
    DESTINATION.mkdir(exist_ok=True, parents=True)
    sheet.save(DESTINATION / f"{tag}.png")
    out = ROOT / "conditioning"
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{tag}.json").write_text(
        json.dumps(
            dict(checkpoint=checkpoint, device=device, models=rows), indent=2, allow_nan=False
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--tag", default="conditioning")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", choices=("matched", "model"), default="model")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    labels = {
        "0015": "Independent",
        "0016": "Every block",
        "0017": "Encoder only",
        "0018": "Decoder only",
        "0019": "Once per scale",
        "ming": "External reference",
    }
    labels.update(dict(item.split("=", 1) for item in args.label))
    assert re.fullmatch(r"[\w-]+", args.tag)
    draw(args.models, labels, args.device, args.checkpoint, args.tag)


if __name__ == "__main__":
    main()
