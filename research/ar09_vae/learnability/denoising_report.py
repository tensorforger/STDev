"""Summarize paired DiT residual measurements and render identical examples across VAEs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from common import IMAGES, RESULTS, SEED, TRAIN, VAE_NAMES, VALIDATION, labels, write_json


def uncertainty(values: np.ndarray) -> tuple[float, float | None]:
    """Mean paired change and stratified standard error for ten balanced classes."""
    matrix = values.reshape(10, -1)
    if matrix.shape[1] == 1:
        return float(matrix.mean()), None
    error = np.sqrt(np.sum(matrix.var(axis=1, ddof=1) / matrix.shape[1])) / 10
    return float(matrix.mean()), float(error)


def compare(records: dict) -> dict:
    summary = {}
    estimate = records["estimate"]
    for tag in ("shuffle", "gaussian"):
        control = records[tag]
        assert abs(estimate["latent_rms"] - control["latent_rms"]) < 1e-6
        differences = {}
        for metric in ("rms", "flat", "edge", "fraction", "incremental_edge_r2"):
            pairs = zip(estimate["per_image"], control["per_image"], strict=True)
            data = np.array([x[metric] - y[metric] for x, y in pairs])
            differences[metric] = uncertainty(data)
        summary[tag] = differences
    return summary


def draw(previews: dict, minute: int, level: str, classes: list[int], path: Path) -> None:
    """Map floating [10,3,128,128] CPU previews in [0,1] to a 2× native-pixel comparison."""
    size = 256
    height = (size + 6) * len(classes) * len(previews) + 146 + (len(classes) - 1) * 18
    width = 6 * (size + 7) + 171
    title = [
        "Original",
        "Clean decode",
        "DiT estimate",
        "DiT error",
        "Shuffled error",
        "Gaussian error",
    ]
    canvas = Image.new("RGB", (width, height), "#101b28")
    pen = ImageDraw.Draw(canvas)
    gain = 4 if float(level) <= 0.1 else 2

    def label(
        x: int, y: int, text: str, scale: int = 19, bold: bool = False, anchor: str = "lm"
    ) -> None:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", scale)
        pen.text((x, y), text, font=font, fill="#ecf1f8" if bold else "#b8cada", anchor=anchor)

    label(18, 30, "One-step denoising errors", 30, True)
    label(
        width - 16,
        30,
        f"Imagenette 128²     /     {minute} min EMA     /     t = {float(level):.2f}     /     CPU float32",
        19,
        anchor="rm",
    )
    label(
        18,
        66,
        f"Error columns show changes from the clean decode at {gain}× amplitude. Gray is unchanged. All three latent errors have the same RMS for each image.",
    )
    for i, caption in enumerate(title):
        label(160 + size // 2 + (size + 7) * i, 106, caption, 20, True, "mm")
    top = 128
    verify = []
    for category in classes:
        for name, images in previews.items():
            clean = images["clean"][category]
            code = f"{level}_"
            fields = [images["source"][category], clean, images[code + "estimate"][category]]
            for tag in ("estimate", "shuffle", "gaussian"):
                fields.append(0.5 + (images[code + tag][category] - clean) * gain)
            display = {"flux2": "FLUX.2", "kvae": "KVAE 3.0"}.get(name, name)
            label(15, top + size // 2, display, 20, True)
            for column, item in enumerate(fields):
                values = item.mul(255).clamp(0, 255).round().byte().permute(1, 2, 0).numpy()
                tile = Image.fromarray(values).resize((size, size), Image.Resampling.NEAREST)
                left = 160 + column * (size + 7)
                canvas.paste(tile, (left, top))
                verify.append((left, top, values))
            top += size + 6
        top += 18
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    saved = np.array(Image.open(path))
    for x, y, values in verify:
        for i in (0, 1):
            for j in (0, 1):
                assert np.array_equal(saved[y + i : y + size : 2, x + j : x + size : 2], values)
    print(path, len(verify), "tiles verified", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minute", choices=(5, 30), type=int, default=30)
    parser.add_argument("--models", nargs="+", default=VAE_NAMES)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--classes", nargs="+", type=int, default=[1, 4], choices=range(10))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.minute = 5
        for model in args.models:
            if model not in ("flux2", "kvae") and not (len(model) == 4 and model.isdigit()):
                parser.error("Select flux2, kvae or four-digit AR09 runs.")
    elif not set(args.models).issubset(VAE_NAMES):
        parser.error("Select models in the matched DiT comparison.")
    results = RESULTS / "quick" if args.quick else RESULTS
    images = IMAGES / "dit-5min" if args.quick else IMAGES
    folder = "denoise_smoke" if args.smoke else "denoise"
    common_labels = labels(VALIDATION)
    dataset = hashlib.sha256((TRAIN / "manifest.json").read_bytes()).hexdigest()
    reference = None
    previews = {}
    scores = {}
    for name in args.models:
        base = results / name / folder
        path = base / f"{args.minute:02d}min"
        record = json.loads(path.with_suffix(".json").read_text())
        assert record["seed"] == SEED and record["name"] == name and record["minute"] == args.minute
        assert record["dataset_sha256"] == dataset
        with (results / name / f"{args.minute:02d}min.pt").open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == record["dit_sha256"]
        paired = (record["examples"], record["noise_seed"], list(record["levels"]))
        if reference is None:
            reference = paired
        assert reference == paired
        expected = torch.arange(10).repeat_interleave(1 if args.smoke else 10)
        assert torch.equal(common_labels[record["examples"]], expected)
        previews[name] = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
        assert torch.equal(previews[name]["source"], previews[args.models[0]]["source"])
        scores[name] = {}
        for level, conditions in record["levels"].items():
            row = compare(conditions)
            scores[name][level] = row
            for tag in row:
                print(
                    name,
                    level,
                    "DiT minus",
                    tag,
                    *[
                        f"{key} {a:.4f}" + (f" ± {b:.4f}" if b is not None else "")
                        for key, (a, b) in row[tag].items()
                    ],
                )
    assert reference
    tag = f"{args.minute:02d}min-" + "-".join(args.models)
    write_json(results / folder / f"{tag}.json", scores)
    for level in reference[2]:
        path = images / folder / f"{tag}-t{round(100 * float(level))}.png"
        draw(previews, args.minute, level, args.classes, path)


if __name__ == "__main__":
    main()
