"""Predict both KVAE subspaces from local VAEs and compare with fixed DiT results."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from generation import ROOT, group, records
from teacher_subspace import (
    DESTINATION,
    LATENTS_STD,
    cache_file,
    predictor_errors,
    projection_scores,
    views,
    write_json,
)

CACHE = ROOT / "subspace_transfer"


def evaluate(names: list[str]) -> dict[str, dict]:
    teacher = torch.load(DESTINATION, weights_only=True, map_location="cpu")
    cache = torch.load(cache_file("kvae"), weights_only=True, map_location="cpu", mmap=True)
    scale = cache["deviation"].flatten().double() * torch.tensor(LATENTS_STD, dtype=torch.float64)
    matrix = scale[:, None] * teacher["pixels"].double()
    fingerprint = hashlib.sha256(matrix.numpy().tobytes()).hexdigest()
    groups = {
        "first8": matrix[:, :8],
        "first16": matrix[:, :16],
        "last16": matrix[:, 16:],
        "last24": matrix[:, 8:],
        "all": matrix,
        "native": torch.eye(32, dtype=torch.float64),
    }
    results = {}
    x, y = views("kvae")
    for student in names:
        path = CACHE / f"{student}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            assert saved["fingerprint"] == fingerprint
            results[student] = saved["scores"]
            continue
        reference, residual = predictor_errors(x, y, (student,))
        scores = {
            key: projection_scores(part, reference, residual)[student]
            for key, part in groups.items()
        }
        write_json(path, dict(fingerprint=fingerprint, scores=scores))
        results[student] = scores
        print(student, *(round(score, 4) for score in scores.values()), flush=True)
    centered_power = y.double().var(dim=(0, 2, 3), correction=0).sum()
    total_power = y.double().square().mean(dim=(0, 2, 3)).sum()
    for row in results.values():
        row["train_centered"] = 1 - (1 - row["native"]) * float(centered_power / total_power)
    return results


def report(minutes: int, inputs: list[dict], measurements: dict[str, dict]) -> None:
    rows = []
    for source in inputs:
        name = source["name"]
        row = dict(
            name=name,
            family=group(source),
            patch_fid=source["patch_fid"],
            generation=source["dit_fid_5min"],
            accuracy=source["dit_accuracy_5min"],
            **measurements[name],
        )
        if source.get("linear_to_kvae") is not None:
            assert abs(source["linear_to_kvae"] - row["train_centered"]) < 2e-6
        rows.append(row)
    assert len(rows) == len(set(row["name"] for row in rows))
    with (ROOT / f"subspace_transfer_{minutes}min.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    numbered = [row for row in rows if row["name"].isdigit()]
    parts = ["first8", "first16", "last16", "last24", "all", "native"]
    print("Spearman with generation FID", *parts)
    for subset in ["All", "Local FLUX.2", "Local KVAE", "From scratch"]:
        actual = [r for r in numbered if r["family"] == subset or subset == "All"]
        if len(actual) < 5:
            continue
        target = np.array([r["generation"] for r in actual])
        values = [spearmanr(target, [r[key] for r in actual]).statistic for key in parts]
        print(subset, len(actual), *(round(v, 4) for v in values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=int, default=30, choices=(30, 120))
    args = parser.parse_args()
    rows = [r for r in records(args.minutes) if "dit_fid_5min" in r]
    measured = evaluate([r["name"] for r in rows])
    report(args.minutes, rows, measured)


if __name__ == "__main__":
    main()
