"""Compare matched reconstruction errors by quintile of ground-truth luminance variation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import DATASETS, ROOT


def patch_difference(prediction: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Per-image Euclidean distances to matching Inception patches [N,16,2048], averaged over 16."""
    return np.linalg.norm(prediction - real, axis=2).mean(1)


def distances(folder: Path, name: str, image_scores: dict) -> dict[str, np.ndarray]:
    """Read paired full-image distances or a separately checked native replay."""
    path = folder / "fidelity" / (name + ".safetensors")
    record = image_scores
    if path.is_file():
        record = load_file(path)
        np.testing.assert_allclose(record["psnr"], image_scores["psnr"], atol=1e-5, rtol=0)
    names = ("alex_lpips", "color_shift_32")
    if not any(key in record for key in names):
        return {}
    values = {key: record[key].astype(np.float64) for key in names}
    if not all(a.shape == (1000,) and np.isfinite(a).all() for a in values.values()):
        raise ValueError(f"Invalid distances for {name}")
    return values


def contrast(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Per-image error change for two versions of the same ordered images."""
    delta = b - a
    return dict(
        baseline=float(a.mean()),
        candidate=float(b.mean()),
        delta=float(delta.mean()),
        se=float(delta.std(ddof=1) / np.sqrt(len(delta))),
        improved=float(np.mean(delta < 0)),
    )


def compare(folder: Path, baseline: str, candidate: str) -> list[dict]:
    """Compute baseline-relative paired statistics in stable ground-truth order."""
    target = load_file(folder / "real.safetensors")["features"]
    first, second = [load_file(folder / (key + ".safetensors")) for key in (baseline, candidate)]
    specs = [json.loads((folder / (key + ".json")).read_text()) for key in (baseline, candidate)]
    if any(s["dataset"] != folder.name or s["count"] != len(target) for s in specs):
        raise ValueError("Only compare complete replays of the same set")
    if specs[0]["source"] != specs[1]["source"]:
        raise ValueError("Select two reconstructions of the same native means")
    edges = second["boundary_gradient"][:, :, 0] / (2 * 1023 * 1024)
    strength = edges[:, 1]
    order = np.argsort(strength, kind="stable")
    patch_distances = [patch_difference(record["features"], target) for record in (first, second)]
    psnr = second["psnr"] - first["psnr"]
    before, after = distances(folder, baseline, first), distances(folder, candidate, second)
    report = []
    for group, indices in enumerate([order, *np.array_split(order, 5)]):
        a, b = [values[indices] for values in patch_distances]
        row = dict(
            group=group,
            count=len(indices),
            reference_gradient=float(strength[indices].mean()),
            texture_ratio=float(edges[indices, 0].sum() / strength[indices].sum()),
            psnr=float(second["psnr"][indices].mean()),
            delta_db=float(psnr[indices].mean()),
            psnr_win=float(np.mean(psnr[indices] > 0)),
            mae_delta=float((second["rgb_mae"] - first["rgb_mae"])[indices].mean()),
            color_delta=float((second["color_bias"] - first["color_bias"])[indices].mean()),
            patch_distance_ratio=float(b.mean() / a.mean()),
            distance_win=float(np.mean(b < a)),
        )
        if before and after:
            row["fidelity"] = {
                key: contrast(before[key][indices], after[key][indices]) for key in before
            }
        report.append(row)
    path = folder / "strata"
    path.mkdir(exist_ok=True)
    output = path / f"{baseline}_to_{candidate}.json"
    temporary = output.with_suffix(".pending")
    temporary.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    temporary.replace(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidates", nargs="+")
    parser.add_argument("--dataset", choices=DATASETS, default="axis")
    args = parser.parse_args()
    folder = ROOT / DATASETS[args.dataset]
    for candidate in args.candidates:
        print(
            args.baseline,
            candidate,
            "group, target, ratio, dB, delta, wins, MAE, color, patch ratio, wins",
        )
        for row in compare(folder, args.baseline, candidate):
            print(
                row["group"], *(f"{v:.4f}" for v in list(row.values())[2:] if isinstance(v, float))
            )
            if "fidelity" in row:
                print(json.dumps(row["fidelity"]))


if __name__ == "__main__":
    main()
