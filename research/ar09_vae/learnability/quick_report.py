"""Combine existing short DiT results with the reference at exactly the same update count."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from analyze import conditional_kid, correct_labels, standard_error
from common import BATCH, IMAGES, RESULTS, SCRATCH, SEED, STEPS, write_json
from metrics import FEATURES, kernel_average
from plot import comparison_sheet
from quick import QUICK, SHEETS, UPDATES
from train import EMA


def paired_results(records: dict, reference: str, tag: str, destination: Path = QUICK) -> None:
    """Compare matched five-minute samples, conditional on training and fixed validation data."""
    cache = torch.load(FEATURES, weights_only=True, map_location="cpu", mmap=True)
    real = cache["real"]
    const = float(kernel_average(real, real, True))
    result = {}
    print(f"Paired with {reference}, KID delta ×1000 (SE), accuracy delta pp (SE)")
    for name in [reference] + [item for item in records if item != reference]:
        record = records[name]
        point = record["points"][0]
        group = torch.load(record["features"], weights_only=True, map_location="cpu")
        classes = group["labels"]
        features = group["features"]
        estimate, pseudo = conditional_kid(features, real)
        assert abs(estimate + const - point["kid"]) < 2e-6
        correct = correct_labels(group, cache["centers"], point["class_accuracy"])
        if name == reference:
            target, original, baseline = classes, pseudo, correct
            continue
        assert torch.equal(target, classes)
        kid, accuracy = pseudo - original, correct - baseline
        result[name] = dict(
            kid_delta=float(kid.mean()),
            kid_se=standard_error(kid, target),
            accuracy_delta=float(accuracy.mean()),
            accuracy_se=standard_error(accuracy, target),
        )
        print(
            name,
            f"{1000 * result[name]['kid_delta']:+.3f} ({1000 * result[name]['kid_se']:.3f})",
            f"{100 * result[name]['accuracy_delta']:+.2f} ({100 * result[name]['accuracy_se']:.2f})",
        )
    write_json(destination / f"{tag}_vs_{reference}.json", dict(reference=reference, paired=result))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--compare-to", help="Paired KID and accuracy SE versus this model")
    args = parser.parse_args()
    if args.smoke and args.compare_to:
        parser.error("paired comparisons require a complete evaluation")
    root = SCRATCH / "quick_smoke" if args.smoke else QUICK
    images = root / "images" if args.smoke else SHEETS
    names = list(args.models)
    if args.compare_to and args.compare_to not in names:
        names.insert(0, args.compare_to)
    if (
        not args.smoke
        and "flux2" not in names
        and (
            (RESULTS / "flux2" / "metrics.json").exists()
            or (root / "flux2" / "metrics.json").exists()
        )
    ):
        names.insert(0, "flux2")
    records = {}
    weights = set()
    draws = set()
    protocol = set()
    print(
        "VAE, train s, generation FID, KID x1000, class %, nearest cosine, 8 vs 4, step excess pp"
    )
    for name in names:
        assert name.isalnum()
        path = root / name / "metrics.json"
        if path.exists():
            point = json.loads(path.read_text())
            metadata = point
            folder = images / name
        else:
            assert not args.smoke
            path = RESULTS / name / "metrics.json"
            metadata = json.loads(path.read_text())
            point = metadata["points"][0]
            folder = IMAGES / "dit" / name
        weights.add(metadata["initial_sha256"])
        protocol.add(
            (
                metadata["batch"],
                metadata["seed"],
                metadata["ema"],
                metadata["euler_steps"],
                point["sampling_seed"],
                point["shift"],
            )
        )
        assert point["steps"] == (256 if args.smoke else UPDATES)
        assert point["samples"] == (80 if args.smoke else 3925)
        draws.add(point["draw"])
        records[name] = dict(
            points=[dict(point, minute=5)],
            image_folder=folder,
            features=path.parent / "05min_features.pt",
        )
        jumps = point.get("coherent_jumps")
        print(
            name,
            round(point["training_seconds"], 1),
            round(point["fid"], 3),
            round(point["kid"] * 1000, 3),
            round(point["class_accuracy"] * 100, 2),
            round(point["nearest_cosine"], 4),
            round(point["boundary_vs_midpoint"], 4),
            round(jumps["excess"] * 100, 2) if jumps and jumps["excess"] is not None else "—",
        )
    assert len(weights) == 1 and len(draws) == 1
    assert protocol == {(BATCH, SEED, EMA, STEPS, 810, 1.0)}
    images.mkdir(exist_ok=True, parents=True)
    tag = "-".join(args.models)
    if args.compare_to:
        paired_results(records, args.compare_to, tag)
        if args.compare_to not in args.models and args.compare_to != "flux2":
            tag = f"{args.compare_to}-{tag}"
    path = images / f"{tag}.png"
    heading = (
        "Smoke · 256 updates" if args.smoke else "Five-minute generation check · 15,136 updates"
    )
    comparison_sheet(records, images, 5, path, rows=2, title_override=heading)
    print(path)


if __name__ == "__main__":
    main()
