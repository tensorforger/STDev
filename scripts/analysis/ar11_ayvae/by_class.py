"""Measure within-class patch FID and paired pixel fidelity on AR11's ordered Axis predictions."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from stdev.paths import BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from paired_fid import FEATURES, ROOT

AXIS = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae"


def classes() -> dict[str, np.ndarray]:
    """Collect photo positions using official source directories, preserving the original order."""
    dataset = json.loads((AXIS / "manifest.json").read_text())
    if dataset["sample_names"] != [f"{i:04d}" for i in range(1000)]:
        raise ValueError("Expected the complete ordered Axis v1 benchmark")
    assignments = np.array([path.split("/")[0] for path in dataset["source_paths"]])
    if len(assignments) != 1000 or len(set(assignments)) != 8:
        raise ValueError("Unexpected class assignments")
    return {name: np.flatnonzero(assignments == name) for name in dict.fromkeys(assignments)}


def distance(reference: np.ndarray, candidate: np.ndarray) -> float:
    """FID from paired [photos, patches, features] arrays even for singular class covariances.

    For centered feature rows X and Y, the trace of the covariance
    geometric mean is the nuclear norm of X Y^T divided by n-1.
    This form avoids inverting a 2048-dimensional covariance when
    a class contains only 1600 patches.
    """
    if candidate.shape != reference.shape or reference.ndim != 3:
        raise ValueError(f"Different or invalid shapes {reference.shape}, {candidate.shape}")
    x, y = [a.reshape(-1, a.shape[-1]).astype(np.float64) for a in (reference, candidate)]
    if len(x) < 2:
        raise ValueError("At least two feature vectors are required")
    mean_x = x.mean(axis=0)
    mean_y = y.mean(axis=0)
    x -= mean_x
    y -= mean_y
    average = np.square(mean_x - mean_y).sum()
    shared = np.linalg.svd(x @ y.T, compute_uv=False).sum()
    residual = (np.square(x).sum() + np.square(y).sum() - 2 * shared) / (len(x) - 1)
    result = float(average + residual)
    if not np.isfinite(result) or result < -1e-8:
        raise ValueError(f"Invalid patch FID {result}")
    return max(0.0, result)


def data_for(tag: str) -> tuple[dict, dict]:
    """Require the full 1000 × 16 patch order and original file digest."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", tag):
        raise ValueError(tag)
    path = FEATURES / f"{tag}.safetensors"
    metadata = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError(f"Feature checksum mismatch for {tag}")
    arrays = load_file(path)
    if arrays["features"].shape != (1000, 16, 2048):
        raise ValueError(f"Expected ordered Axis patch activations for {tag}")
    if tag != "real":
        settings = metadata["settings"]
        if settings["dataset"] != AXIS.name or settings["images"] != 1000 or settings["hff"]:
            raise ValueError(settings)
        if abs(arrays["psnr"].mean() - metadata["reference_psnr"]) > 0.001:
            raise ValueError(f"PSNR mismatch on {tag}")
    return arrays, metadata


def evaluate(tag: str, reference: np.ndarray, groups: dict[str, np.ndarray]) -> dict:
    arrays, metadata = data_for(tag)
    rows = {}
    for name, positions in groups.items():
        scores = arrays["psnr"][positions]
        rows[name] = dict(
            photos=len(positions),
            patch_fid=distance(reference[positions], arrays["features"][positions]),
            psnr=float(scores.mean()),
            psnr_median=float(np.median(scores)),
        )
    record = dict(tag=tag, metadata=metadata, rows=rows)
    directory = ROOT / "by_class"
    directory.mkdir(exist_ok=True, parents=True)
    (directory / f"{tag}.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    groups = classes()
    real = data_for("real")[0]["features"]
    results = []
    for tag in args.names:
        if args.reuse:
            _, meta = data_for(tag)
            report = json.loads((ROOT / "by_class" / f"{tag}.json").read_text())
            if report["metadata"]["sha256"] != meta["sha256"]:
                raise ValueError(f"Stale class scores for {tag}")
        else:
            report = evaluate(tag, real, groups)
        results.append(report)
    print("| Axis class | Images | " + " | ".join(args.names) + " |")
    print("|---|---:|" + "---:|" * len(results))
    for label, selection in groups.items():
        cells = [f"| {label} | {len(selection)}"]
        for report in results:
            row = report["rows"][label]
            cells.append(f"{row['patch_fid']:.3f} / {row['psnr']:.2f}")
        print(" | ".join(cells) + " |")
    cells = ["| All classes pooled | 1000"]
    for report in results:
        meta = report["metadata"]
        cells.append(f"{meta['reference_patch_fid']:.3f} / {meta['reference_psnr']:.2f}")
    print(" | ".join(cells) + " |")


if __name__ == "__main__":
    main()
