"""Measure phase flips of Axis 0841 after bounded RGB changes to a standalone crop."""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from worst_case import MODELS
from worst_report import Results, Sheet, name_label

FREQUENCY = 253 / 2048
SOURCE = "#70d4bf"
OUTPUT = "#fca775"


def rgb(image: torch.Tensor) -> np.ndarray:
    """uint8 RGB [3,H,W] to float64 [H,W,3] in [0,1]."""
    return image.permute(1, 2, 0).numpy().astype(np.float64) / 255


def luma(x: np.ndarray) -> np.ndarray:
    """RGB [H,W,3] in [0,1] to brightness [H,W]."""
    return x @ np.array([0.2126, 0.7152, 0.0722])


def measure(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compare RGB [H,W,3] arrays in [0,1] on a common interior and in frequency space."""
    width = x.shape[1]
    wave = np.hanning(width) * np.exp(-2j * np.pi * FREQUENCY * np.arange(width))
    a, b = [luma(frame) for frame in (x, y)]
    source = (a - a.mean(1, keepdims=True)) @ wave
    output = (b - b.mean(1, keepdims=True)) @ wave
    gain = source.conj().dot(output) / source.conj().dot(source)
    shifts = np.arange(-5, 6)
    errors = np.array([np.square(x[:, 6:-6] - y[:, 6 + i : -6 + i]).mean() for i in shifts])
    return dict(
        in_phase=float(gain.real),
        magnitude=float(abs(gain)),
        phase_deg=float(np.angle(gain, deg=True)),
        mse=float(errors[5]),
        mse_plus4=float(errors[9]),
        mse_minus4=float(errors[1]),
        smallest_mse=float(errors.min()),
        offset=int(shifts[errors.argmin()]),
    )


def center(image: torch.Tensor) -> torch.Tensor:
    """Central 64² RGB window of one uint8 [3,H,W] input."""
    left = image.shape[1] // 2 - 32
    return image[:, left : left + 64, left : left + 64]


def plot(results: Results) -> None:
    sheet = Sheet(1740, 250 + 278 * len(results.names))
    sheet.text(25, 34, "Can a small RGB change reverse the circuit traces?", 31, True)
    sheet.text(1714, 34, f"Axis 0841    /    {results.size}²    /    ±8 levels", 19, False, "rm")
    sheet.text(
        25,
        82,
        "Each tile magnifies the central 64² pixels by 4×. The chart averages brightness over the same 64 rows.",
        19,
    )
    for i, desc in enumerate(("Original", "Clean decode", "Optimized", "New decode")):
        sheet.text(168 + 264 * i + 128, 127, desc, 19, True, "mm")
    for start, color, desc in ((1260, SOURCE, "Optimized input"), (1480, OUTPUT, "New decode")):
        sheet.pen.line((start, 127, start + 27, 127), fill=color, width=4)
        sheet.text(start + 39, 127, desc, 18, True)
    clean = results.inputs["control"]["clean_circuit"]
    ref = rgb(clean)
    identity = measure(ref, ref)
    assert math.isclose(identity["in_phase"], 1, abs_tol=1.0e-10)
    rows = []
    for i, name in enumerate(results.names):
        top = 153 + 278 * i
        original = results.output("control", name, "clean_circuit")
        image = results.inputs[name]["circuit"]
        output = results.output(name, name, "circuit")
        clean_stats = measure(ref, rgb(original))
        new_stats = measure(rgb(image), rgb(output))
        direct = measure(ref, rgb(image))
        rows.append(
            dict(
                model=name,
                **new_stats,
                **{"clean_" + k: v for k, v in clean_stats.items()},
                input_phase=direct["phase_deg"],
                input_gain=direct["magnitude"],
            )
        )
        sheet.text(18, top + 46, name_label(name), 21, True)
        sheet.text(18, top + 91, "In-phase gain", 16)
        sheet.text(
            18, top + 121, f"{clean_stats['in_phase']:.2f} → {new_stats['in_phase']:.2f}", 17, True
        )
        sheet.text(18, top + 164, "New phase", 16)
        label = (
            f"{new_stats['phase_deg']:+.1f}°" if new_stats["magnitude"] >= 0.05 else "Weak signal"
        )
        sheet.text(18, top + 194, label, 18, True)
        for column, data in enumerate((clean, original, image, output)):
            sheet.paste(168 + 264 * column, top, center(data))
        left = 1252
        for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
            yy = top + 239 - 224 * frac
            sheet.pen.line((left, yy, left + 454, yy), fill="#294058", width=1)
        for k in range(0, 64, 8):
            xx = left + k * 454 / 63
            sheet.pen.line((xx, top + 15, xx, top + 239), fill="#294058", width=1)
        for data, color in ((image, SOURCE), (output, OUTPUT)):
            curve = luma(rgb(center(data))).mean(0)
            sheet.pen.line(
                [(left + x * 454 / 63, top + 239 - 224 * level) for x, level in enumerate(curve)],
                fill=color,
                width=3,
            )
        print(
            name,
            *(
                round(v, 5)
                for v in (
                    direct["phase_deg"],
                    clean_stats["in_phase"],
                    new_stats["in_phase"],
                    new_stats["phase_deg"],
                    new_stats["mse"],
                    new_stats["mse_plus4"],
                )
            ),
        )
    sheet.text(
        24,
        sheet.canvas.height - 55,
        "Gain uses the entire crop at 8.095 px per cycle. Negative gain means reversal. Phase is hidden when the recovered amplitude is below 5%.",
        18,
    )
    sheet.save(results.export / "phase.png")
    with (results.export / "phase.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--tag", default="rgb256")
    args = parser.parse_args()
    assert args.tag.replace("_", "").isalnum()
    plot(Results(args.tag, list(args.models)))


if __name__ == "__main__":
    main()
