"""Measure grid artifacts and texture loss on the 12 fixed Axis comparison images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

PHASE = "ar12_taiga"
BENCHMARK = "axis_v1_1k_taiga"
TRUTH = BENCHMARK_DATA_DIRECTORY / BENCHMARK / "ground_truth"
SAVED = (0, 18, 107, 203, 323, 484, 500, 641, 713, 805, 902, 995)
PERIODS = (2, 4, 8, 16, 64)


def decoded_path(identity: str) -> Path:
    token, *other = identity.split("/")
    if token.isdigit():
        return (
            RESEARCH_OUTPUTS_DIRECTORY
            / PHASE
            / f"run_{int(token):04d}"
            / "benchmark"
            / Path(*other)
        )
    return BENCHMARK_OUTPUTS_DIRECTORY / BENCHMARK / f"reference_{token}" / Path(*other)


def read(directory: Path, number: int) -> np.ndarray:
    path = directory / f"{number:04d}.png"
    value = cv2.imread(str(path))
    if value is None or value.shape != (1024, 1024, 3):
        raise ValueError(path)
    return value.astype(np.float32) @ np.asarray([0.114, 0.587, 0.299], np.float32)


def descriptor(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Aggregate edge and high-pass energy in byte levels for one 1024² luminance array."""
    horizontal = np.diff(image, axis=1)
    vertical = np.diff(image, axis=0)
    intensity = np.abs(horizontal) + np.abs(vertical.T)
    values = [np.square(horizontal).mean() + np.square(vertical).mean()]
    for period in PERIODS:
        values.append(intensity[:, period - 1 :: period].mean() / intensity.mean())
    high = image - cv2.blur(image, (3, 3))
    values.extend([np.square(high).mean(), np.square(high[mask]).sum()])
    return np.asarray(values, dtype=np.float64)


def flat_mask(truth: np.ndarray) -> np.ndarray:
    """Flat 16² reference regions with less than two levels of luminance variation."""
    blocks = truth.reshape(64, 16, 64, 16).transpose(0, 2, 1, 3)
    selected = blocks.std(axis=(2, 3)) < 2
    mask = np.repeat(np.repeat(selected, 16, axis=0), 16, axis=1).astype(np.uint8)
    return cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)


def compare(identities: list[str]) -> dict:
    totals = {name: [] for name in ["original", *identities]}
    offset = {name: np.zeros((16, 16), dtype=np.float64) for name in totals}
    flat = 0
    for number in SAVED:
        truth = read(TRUTH, number)
        mask = flat_mask(truth)
        flat += int(mask.sum())
        for name in totals:
            image = truth if name == "original" else read(decoded_path(name), number)
            totals[name].append(descriptor(image, mask))
            error = image - truth
            offset[name] += error.reshape(64, 16, 64, 16).mean((0, 2))
    control = np.sum(totals["original"], axis=0)
    result = {}
    for name, rows in totals.items():
        values = np.sum(rows, axis=0)
        ratio = values / control
        period = {str(p): float(v) for p, v in zip(PERIODS, ratio[1:-2], strict=True)}
        result[name] = dict(
            edge_rms=float(np.sqrt(ratio[0])),
            relative_boundary=period,
            highpass_rms=float(np.sqrt(ratio[-2])),
            flat_highpass_levels=float(np.sqrt(values[-1] / flat)),
            phase_rms_levels=float(np.std(offset[name]) / len(rows)),
        )
    return dict(samples=list(SAVED), flat_pixels=flat, results=result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("identities", nargs="+")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = compare(args.identities)
    folder = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "diagnostics"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / (args.name + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "method    edge_rms highpass flat_levels phase_levels    relative boundaries [2,4,8,16,64]"
    )
    for name, row in report["results"].items():
        values = [
            row[k] for k in ("edge_rms", "highpass_rms", "flat_highpass_levels", "phase_rms_levels")
        ]
        values.extend(row["relative_boundary"].values())
        print(f"{name:20}", *(f"{v:.3f}" for v in values))


if __name__ == "__main__":
    main()
