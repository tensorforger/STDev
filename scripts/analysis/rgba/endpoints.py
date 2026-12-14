"""Audit opacity floor corrections for lost low-density details on the recorded reconstructions."""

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

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "endpoints"
MODES = ("recorded", "remove_one", "margin4", "local_one")
REGIONS = {
    "empty": (0, 0),
    "one": (1, 1),
    "faint": (1, 4),
    "low": (5, 15),
    "middle": (16, 239),
    "high": (240, 250),
    "nearly_solid": (251, 254),
    "solid": (255, 255),
}


def dark_region(alpha: np.ndarray) -> np.ndarray:
    """Find pixels where the 5×5 local mean of [H,W] opacity bytes rounds to zero."""
    return (
        cv2.boxFilter(alpha, cv2.CV_16U, (5, 5), normalize=False, borderType=cv2.BORDER_REPLICATE)
        <= 12
    )


def output_levels(values: np.ndarray, dark: np.ndarray, mode: str) -> np.ndarray:
    """Apply a source-independent transformation to quantized alpha values with a matching binary mask."""
    if mode == "recorded":
        return values
    if mode == "margin4":
        return (
            np.rint((values.astype(np.float32) - 4.0) * (255.0 / 247.0))
            .clip(0, 255)
            .astype(values.dtype)
        )
    if mode == "remove_one":
        return np.where(values == 1, 0, values)
    if mode == "local_one":
        return np.where((values == 1) & dark, 0, values)
    raise ValueError(mode)


def metrics(hist: np.ndarray, mode: str) -> dict:
    """Summarize [2,256,256] counts by local mean, reference level and observed level."""
    local, source, original = np.indices(hist.shape, dtype=np.int32)
    result = output_levels(original, local == 1, mode)
    error = result - source
    table = {}
    for region, (lower, upper) in REGIONS.items():
        valid = (source >= lower) & (source <= upper)
        weights = hist * valid
        total = int(weights.sum())
        if not total:
            continue

        def pool(values: np.ndarray) -> float:
            """Average a per-bin value over matching pixels."""
            return float((weights * values).sum() / total)

        table[region] = dict(
            pixels=total,
            mae_bytes=pool(abs(error)),
            bias_bytes=pool(error),
            exact=pool(error == 0),
            at_zero=pool(result == 0),
            new_zero=pool((original > 0) & (result == 0)),
            at_max=pool(result == 255),
            minimum_preserved=pool(np.minimum(source, result)) / max(pool(source), 1e-10),
        )
    return table


def measure(name: str, truth: np.ndarray, kinds: list[str]) -> dict:
    """Count predictions by reference intensity from source and reconstruction [N,2,256,256] byte opacity."""
    path = folder(name)
    settings = json.loads((path / "metrics.json").read_text())["settings"]
    save = OUT / (name + ".json")
    if save.exists():
        record = json.loads(save.read_text())
        if settings == record["settings"]:
            return record
    result = evaluate(path, truth, kinds, settings)
    save.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def evaluate(path: Path, truth: np.ndarray, kinds: list[str], settings: dict) -> dict:
    """Measure endpoint retention in byte roundtrips against [N,2,256,256] reference opacity."""
    guess = np.load(path / "roundtrips.npy", mmap_mode="r")[..., 3].reshape(truth.shape)
    groups = sorted(set(kinds)) + ["native", "faint_interiors"]
    hist = {key: np.zeros((2, 256, 256), dtype=np.int64) for key in groups}
    faint_subjects = []
    check = []
    for i, kind in enumerate(kinds):
        counts = np.zeros((2, 256, 256), dtype=np.int64)
        area = 0
        for expected, reconstructed in zip(truth[i], guess[i], strict=True):
            anchor = expected.astype(np.int32) * 256 + reconstructed
            indices = anchor + dark_region(reconstructed).astype(np.int32) * 65536
            count = np.bincount(indices.ravel(), minlength=131072).reshape(2, 256, 256)
            check.append(
                (count * np.abs(np.arange(256)[:, None] - np.arange(256)[None, :])).sum()
                / expected.size
                / 255
            )
            counts += count
            if i < 1024:
                stencil = np.ones((9, 9), dtype=np.uint8)
                inside = (cv2.erode(expected, stencil) > 0) & (cv2.dilate(expected, stencil) <= 4)
                area += int(inside.sum())
                if inside.any():
                    hist["faint_interiors"] += np.bincount(
                        indices[inside], minlength=131072
                    ).reshape(2, 256, 256)
        hist[kind] += counts
        if i < 1024:
            hist["native"] += counts
        if area:
            faint_subjects.append([area, i])
    np.testing.assert_allclose(
        check, np.load(path / "per_foreground.npz")["alpha_mae"].ravel(), atol=2e-6, rtol=0
    )
    assert hist["native"].sum() == 1024 * 2 * 256 * 256
    result = dict(
        settings=settings,
        subjects=sorted(faint_subjects, reverse=True),
        groups={
            group: {mode: metrics(values, mode) for mode in MODES} for group, values in hist.items()
        },
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    truth = np.load(DATA / "rgba.npy", mmap_mode="r")[..., 3]
    kinds = [x["kind"] for x in json.loads((DATA / "manifest.json").read_text())["assets"]]
    for name in args.names:
        assert re.fullmatch(r"[0-9]{4}|ming|oracle", name)
        record = measure(name, truth, kinds)
        print(name, len(record["subjects"]), record["subjects"][:3], flush=True)
        for group in ("native", "soft", "aim_transparent", "faint_interiors"):
            section = record["groups"][group]
            for mode, table in section.items():
                if "faint" not in table:
                    continue
                print(
                    name,
                    group,
                    mode,
                    table["faint"]["pixels"],
                    *(
                        round(item, 5)
                        for item in (
                            table.get("empty", {}).get("mae_bytes", 0),
                            table["faint"]["mae_bytes"],
                            table["faint"]["at_zero"],
                            table["faint"]["minimum_preserved"],
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
