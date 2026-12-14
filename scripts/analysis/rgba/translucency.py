"""Separate subtle broad gradients from high-contrast detail in partially transparent interiors."""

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

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "translucency"
LEVELS = ("interior", "smooth", "detailed")
AREA = 1024
NORMALIZED = np.arange(256, dtype=np.float32) * np.float32(1 / 255)


def classify(alpha: np.ndarray) -> np.ndarray:
    """Map [H,W] reference opacity bytes to 0 outside, 1 smooth or 2 detailed partial coverage."""
    positive = (
        cv2.erode(alpha, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        > 0
    )
    normalized = NORMALIZED[alpha]
    partial = positive & (normalized >= 26 / 255) & (normalized <= 229 / 255)
    extent = cv2.morphologyEx(normalized, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return np.where(partial, 1 + (extent > 8 / 255).astype(np.uint8), 0)


def summarize(table: np.ndarray) -> dict:
    """Aggregate [N,2,3] counts, absolute and signed byte errors in equal-subject and pooled views."""
    mass = table[..., 0]
    broad = mass >= AREA
    absolute = table[..., 1] / 255
    bias = table[..., 2] / 255
    present = mass > 0

    def subject_mean(mask: np.ndarray) -> float | None:
        per_view = np.divide(absolute, mass, out=np.zeros_like(absolute), where=mask)
        valid = mask.any(1)
        if not valid.any():
            return None
        return float((per_view[valid].sum(1) / mask[valid].sum(1)).mean())

    return dict(
        pixels=int(mass.sum()),
        subjects=int(present.any(1).sum()),
        broad_subjects=int(broad.any(1).sum()),
        small_views=int(((mass < 64) & present).sum()),
        views=int(present.sum()),
        mae=subject_mean(present),
        broad_mae=subject_mean(broad),
        pooled_mae=float(absolute.sum() / mass.sum()) if mass.sum() else None,
        pooled_bias=float(bias.sum() / mass.sum()) if mass.sum() else None,
    )


def measure(name: str, truth: np.ndarray, kinds: np.ndarray, masks: np.ndarray) -> dict:
    """Score predicted alpha using [N,2,H,W] reference and region masks."""
    root = folder(name)
    settings = json.loads((root / "metrics.json").read_text())["settings"]
    path = OUT / (name + ".json")
    if path.exists():
        record = json.loads(path.read_text())
        if record["settings"] == settings:
            return record
    predicted = np.load(root / "roundtrips.npy", mmap_mode="r")[..., 3].reshape(truth.shape)
    rows = np.zeros((len(kinds), 2, len(LEVELS), 3), dtype=np.int64)
    for index in range(len(kinds)):
        for view in range(2):
            key = masks[index, view]
            area = key != 0
            values = key[area]
            error = predicted[index, view][area].astype(np.int16) - truth[index, view][area]
            for col, data in enumerate((None, np.abs(error), error)):
                counts = np.bincount(values, weights=data, minlength=3)
                counts[0] = counts[1:].sum()
                rows[index, view, :, col] = counts
    groups = {
        "native": np.arange(len(kinds)) < 1024,
        **{kind: kinds == kind for kind in sorted(set(kinds))},
    }
    record = dict(settings=settings, minimum=AREA, groups={})
    for key, mask in groups.items():
        record["groups"][key] = {
            label: summarize(rows[mask, :, i]) for i, label in enumerate(LEVELS)
        }
    stored = np.load(root / "per_foreground.npz")["interior_mae"]
    measured = rows[:, :, 0, 1] / 255 / np.maximum(rows[:, :, 0, 0], 1)
    np.testing.assert_array_equal(np.isfinite(stored), rows[:, :, 0, 0] > 0)
    np.testing.assert_allclose(
        measured[np.isfinite(stored)], stored[np.isfinite(stored)], atol=2e-6, rtol=0
    )
    path.write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    truth = np.load(DATA / "rgba.npy", mmap_mode="r")[..., 3]
    kinds = np.array(
        [row["kind"] for row in json.loads((DATA / "manifest.json").read_text())["assets"]]
    )
    masks = np.stack([classify(a) for a in truth.reshape(-1, 256, 256)]).reshape(truth.shape)
    for name in args.names:
        assert re.fullmatch(r"[0-9]{4}|ming|oracle", name)
        record = measure(name, truth, kinds, masks)
        for group in ("native", "soft", "aim_transparent"):
            results = record["groups"][group]
            print(
                name,
                group,
                "all / broad / pooled, smooth and detailed pooled",
                *[
                    round(v, 5) if v is not None else "—"
                    for v in [
                        results["interior"][key] for key in ("mae", "broad_mae", "pooled_mae")
                    ]
                    + [results[k]["pooled_mae"] for k in ("smooth", "detailed")]
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
