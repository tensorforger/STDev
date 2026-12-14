"""Distinguish isolated one-byte speckle from smooth opacity errors in empty neighborhoods."""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from compare import DATA, folder

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "empty_texture"


def regions(truth: np.ndarray) -> np.ndarray:
    """[H,W] reference opacity bytes to valid centers at least 16 pixels from nonempty areas."""
    return (
        cv2.erode(
            (truth == 0).astype(np.uint8),
            np.ones((33, 33), dtype=np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )


def summarize(guess: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """[H,W] opacity bytes and mask to pooled high-frequency and area statistics."""
    support = (guess > 0).astype(np.uint8)
    counts = cv2.boxFilter(support, cv2.CV_16U, (3, 3), normalize=False)
    touched = cv2.boxFilter(support, cv2.CV_16U, (17, 17), normalize=False)
    mean = cv2.boxFilter(guess, cv2.CV_32F, (5, 5))
    a = guess.astype(np.float32)
    differences = np.abs(a - np.roll(a, 1, axis=0)) + np.abs(a - np.roll(a, 1, axis=1))
    independent = valid & (support > 0) & (counts == 1)
    return np.array(
        [
            valid.sum(),
            a[valid].sum(),
            support[valid].sum(),
            independent.sum(),
            (touched[valid] > 0).sum(),
            ((touched[valid] > 0) & (touched[valid] < 289)).sum(),
            (np.abs(a - mean)[valid]).sum(),
            differences[valid].sum() / 2,
            (guess[valid] > 1).sum(),
        ],
        dtype=np.float64,
    )


def measure(name: str, masks: np.ndarray) -> dict:
    """Native [2048,256,256] byte reference support masks to empty-area texture diagnostics."""
    root = folder(name)
    settings = json.loads((root / "metrics.json").read_text())["settings"]
    path = OUT / (name + ".json")
    if path.exists():
        record = json.loads(path.read_text())
        if record["settings"] == settings:
            return record
    observed = np.load(root / "roundtrips.npy", mmap_mode="r")[: len(masks), ..., 3]
    rows = np.stack([summarize(y, m) for y, m in zip(observed, masks, strict=True)])
    values = rows.sum(0)
    total = values[0]
    assert total > 0
    fields = (
        "mean",
        "nonzero",
        "isolated",
        "touched",
        "mixed",
        "highpass",
        "difference",
        "above_one",
    )
    summary = {key: float(v / total) for key, v in zip(fields, values[1:], strict=True)}
    features = np.load(root / "render_features.npy", mmap_mode="r")
    assert len(features) == len(observed)
    record = dict(
        settings=settings,
        summary=summary,
        pixels=int(total),
        assets=int((rows[:, 0].reshape(-1, 2).sum(1) > 0).sum()),
    )
    path.write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    truth = np.load(DATA / "rgba.npy", mmap_mode="r")[:1024, ..., 3].reshape(-1, 256, 256)
    masks = np.stack([regions(x) for x in truth])
    for name in args.names:
        assert re.fullmatch(r"[0-9]{4}|ming|oracle", name)
        record = measure(name, masks)
        print(
            name,
            record["pixels"],
            record["assets"],
            *[round(v, 5) for v in record["summary"].values()],
            flush=True,
        )


if __name__ == "__main__":
    main()
