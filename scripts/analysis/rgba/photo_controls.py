"""Separate full-code generation on opaque photos from reusing a fixed 32-channel RGB model."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from compare import ACCENT, BACKGROUND, DESTINATION, INK, MUTED, font

PREVIOUS = RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / "learnability" / "quick" / "0133"
ROOT = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba" / "learnability" / "photo"
CONTROL = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "width_probe" / "photo"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "photo_controls"
SERIES = (
    (
        "RGB only",
        (
            ("full", "0133    Original RGB"),
            ("0028-rgb", "0028    Ignore 32 opacity codes"),
            ("0037-rgb", "0037    Ignore 16 opacity codes"),
        ),
    ),
    (
        "Full joint code",
        (
            ("0015", "0015    Small side network"),
            ("0032", "0032    Direct 4"),
            ("0031", "0031    Direct 8"),
            ("0038", "0038    Linear 8"),
            ("0030", "0030    Direct 16"),
            ("0037", "0037    Linear 16"),
            ("0028", "0028    Untuned pair"),
            ("0029", "0029    Tuned pair"),
        ),
    ),
    ("Width control", (("0028-solid", "0028    Zero opacity targets"),)),
    ("Shared code", (("0000", "0000    Shared 32"), ("ming", "Ming    Shared 16"))),
)


def read(path: Path) -> dict:
    return json.loads((path / "metrics.json").read_text())


def prediction(path: Path) -> dict:
    return torch.load(path / "predictions.pt", map_location="cpu", weights_only=True, mmap=True)


def snapshot(path: Path, record: dict) -> dict:
    filename = record["training"]["points"]["matched"]["ema_file"]
    return torch.load(path / filename, map_location="cpu", weights_only=True, mmap=True)


def entries(seed: int) -> dict:
    torch.set_num_threads(5)
    root = ROOT / str(seed)
    baseline = read(root / "full")
    initial = baseline["training"]
    reference = prediction(root / "full")
    parameters = snapshot(root / "full", baseline)
    if seed == 910:
        ar09 = read(PREVIOUS)
        assert ar09["draw"] == initial["points"]["matched"]["draw"]
        assert ar09["initial_sha256"] == initial["initial"]
        assert ar09["dataset_sha256"] == baseline["data"]["train_sha256"]
    records = {}
    for section, models in SERIES:
        for name, label in models:
            path = (CONTROL / str(seed) if name.endswith("-solid") else root) / name
            record = read(path)
            args = record.get("settings", record)
            assert args["seed"] == seed and not args["smoke"] and args["task"] == "photo"
            assert args["posterior"] == "mean" and args["dtype"] == "bf16" and args["hff"] is None
            train = record["training"]
            checkpoint = train["points"]["matched"]
            scores = record["results"]["matched"]
            assert train["trunk"] == initial["trunk"] and checkpoint["steps"] == 15136
            assert checkpoint["draw"] == initial["points"]["matched"]["draw"]
            assert (
                scores["steps"] == 24
                and scores["samples"] == 3925
                and scores["sampling_seed"] == 810
            )
            for key in ("train_sha256", "test_sha256"):
                assert record["data"][key] == baseline["data"][key]
            predictions = prediction(path)
            assert torch.equal(predictions["labels"], reference["labels"])
            channels = record["data"]["channels"]
            differences = {}
            if section in ("RGB only", "Full joint code", "Width control"):
                for key in ("center", "scale"):
                    differences[key] = float(
                        np.max(np.abs(np.array(record["data"][key][:32]) - baseline["data"][key]))
                    )
                    assert differences[key] < 1e-5
            if section == "RGB only":
                assert train["initial"] == initial["initial"] and channels == 32
                state = snapshot(path, record)
                assert parameters.keys() == state.keys()
                differences["ema_tensors"] = sum(
                    not torch.equal(val, state[k]) for k, val in parameters.items()
                )
                differences["predictions"] = int(
                    (reference["latents"] != predictions["latents"]).any(dim=(1, 2, 3)).sum()
                )
                differences["prediction_rms"] = float(
                    (reference["latents"] - predictions["latents"]).square().mean().sqrt()
                )
            if name == "0028-solid":
                assert record["identity"]["opacity_pixels"] == 3925 * 128 * 128
                assert record["data"]["constant"] == list(range(32, 64))
                assert read(root / "0028")["training"]["initial"] == train["initial"]
            point = dict(
                label=label,
                group=section,
                width=channels,
                weights=args["weights"],
                fid=scores["fid"],
                kid=scores["kid"],
                accuracy=scores["class_accuracy"],
                leak=scores["leakage"],
                validation=scores["denoising"]["0.5"],
                timed=record["results"]["timed"]["fid"],
                timed_steps=train["points"]["timed"]["steps"],
                differences=differences,
            )
            records[name] = point
            print(
                name,
                channels,
                *(round(point[k], 5) for k in ("fid", "kid", "accuracy", "leak", "timed")),
                differences,
                flush=True,
            )
    return dict(
        models=records,
        seed=seed,
        draw=initial["points"]["matched"]["draw"],
        trunk=initial["trunk"],
        ar09=ar09["fid"] if seed == 910 else None,
    )


def draw(record: dict) -> None:
    rows = record["models"]
    width, height = 1590, 1130
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    pen = ImageDraw.Draw(canvas)

    def label(
        x: int,
        y: int,
        value: str,
        size: int = 19,
        color: str = INK,
        bold: bool = False,
        anchor: str = "lm",
    ) -> None:
        pen.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)

    label(45, 55, "AR10     /     Learning to generate opaque photographs", 35, INK, True)
    label(
        47,
        108,
        "The same DiT trunk, training images, noise draws and 15,136 updates. Each row trains on the channels shown.",
        21,
        MUTED,
    )
    label(48, 170, "Channels the generator learns", 21, ACCENT, True)
    label(515, 170, "Width", 17, MUTED, True, "mm")
    label(618, 170, "Photo FID   ↓", 19, MUTED, True)
    label(1255, 170, "KID  ↓", 17, MUTED, True, "rm")
    label(1395, 170, "Class  ↑", 17, MUTED, True, "rm")
    label(1532, 170, "FID at 5m", 17, MUTED, True, "rm")
    low = min(115, int(min(x["fid"] for x in rows.values())) - 2)
    high = max(160, int(max(x["fid"] for x in rows.values())) + 1)

    def project(value: float) -> int:
        return int(620 + (value - low) / (high - low) * 436)

    baseline = rows["full"]["fid"]
    y = 200
    for i, (section, models) in enumerate(SERIES):
        color = (ACCENT, "#80baf4", "#fbc774", "#c3a6ff")[i]
        label(47, y + 17, section, 18, color, True)
        y += 39
        for index, (name, _) in enumerate(models):
            point = rows[name]
            middle = y + 23
            pen.rectangle(
                (37, y, width - 36, y + 44), fill="#192d3e" if index % 2 == 0 else "#152637"
            )
            label(57, middle, point["label"], 19, INK)
            label(515, middle, str(point["width"]), 19, INK, True, "mm")
            x = project(point["fid"])
            pen.rounded_rectangle((618, middle - 5, x, middle + 5), radius=5, fill=color)
            pen.line((project(baseline), y + 3, project(baseline), y + 42), fill="#acd0cf", width=1)
            label(x + 12, middle, f"{point['fid']:.2f}", 18, color, True)
            label(1255, middle, f"{point['kid']:.4f}", 18, INK, False, "rm")
            label(1395, middle, f"{point['accuracy']:.1%}", 18, INK, False, "rm")
            label(1532, middle, f"{point['timed']:.2f}", 18, MUTED, False, "rm")
            y += 46
        y += 7
    assert y < 1040
    label(
        47,
        1052,
        "Imagenette 128²   ·   3,925 held out   ·   bf16 VAE means   ·   EMA   ·   24 uniform Euler steps   ·   seed "
        + str(record["seed"])
        + "   ·   no guidance or HFF",
        19,
        MUTED,
    )
    label(
        47,
        1090,
        "Bars start at "
        + str(low)
        + " FID. Vertical marks show RGB 0133. The 64-channel control still adds noise to the 32 zero targets.",
        18,
        MUTED,
    )
    DESTINATION.mkdir(exist_ok=True, parents=True)
    canvas.save(DESTINATION / f"photo-controls-{record['seed']}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=910)
    args = parser.parse_args()
    record = entries(args.seed)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{args.seed}.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    draw(record)


if __name__ == "__main__":
    main()
