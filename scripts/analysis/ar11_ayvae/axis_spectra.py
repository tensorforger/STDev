"""Measure detail strength and alignment in the saved AR11 gallery or paired full evaluations."""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from axis_examples import DESTINATION, EXAMPLES, pixels, rgb_baseline
from frequency import RINGS, estimates, ratios, save, statistics
from paired_fid import FEATURES


def gallery() -> dict[str, np.ndarray]:
    """Recover the image pairs verified when the gallery was built."""
    record = json.loads((DESTINATION / "compare.json").read_text())

    def load(directory: str) -> torch.Tensor:
        """Return the eight ordered RGB photos as CPU FP32 [8,3,1024,1024] in [0,1]."""
        values = []
        for example in record["examples"]:
            name = directory + "/" + example["name"] + ".png"
            file = DESTINATION / name
            if hashlib.sha256(file.read_bytes()).hexdigest() != record["files"][name]:
                raise ValueError(f"Image changed since packaging {file}")
            values.append(pixels(file))
        return torch.stack(values)

    target = load("reference")
    return {
        method["name"]: statistics(load(method["folder"]), target).numpy()
        for method in record["models"]
    }


def display(results: dict[str, np.ndarray]) -> None:
    print("| Model | " + " | ".join(RINGS) + " |")
    print("|---|" + "---:|" * len(RINGS))
    for label, per_image in results.items():
        pooled = ratios(per_image.sum(axis=0))[: len(RINGS)]
        measures = " | ".join(f"{row[0]:.3f} / {row[4]:.3f}" for row in pooled)
        print(f"| {label} | {measures} |")


def report_intervals(results: dict[str, np.ndarray]) -> None:
    """Use the same 10,000 resampled image sets for each approach, ordered by method."""
    reference, *alternatives = results
    records = {}
    correlations = {}
    for tag, values in results.items():
        draws = estimates(values[:, : len(RINGS)])
        low, high = np.quantile(draws[1:], [0.025, 0.975], axis=0)
        correlations[tag] = draws[:, -1, 4]
        records[tag] = dict(observed=draws[0].tolist(), lower=low.tolist(), upper=high.tolist())
        print(
            tag,
            f"finest power {draws[0, -1, 0]:.4f} [{low[-1, 0]:.4f}, {high[-1, 0]:.4f}]",
            f"correlation {draws[0, -1, 4]:.4f} [{low[-1, 4]:.4f}, {high[-1, 4]:.4f}]",
        )
    for tag in alternatives:
        difference = correlations[tag] - correlations[reference]
        low, high = np.quantile(difference[1:], [0.025, 0.975])
        records[tag]["paired_finest_correlation"] = [float(difference[0]), float(low), float(high)]
        print(f"{tag} minus {reference} correlation {difference[0]:.5f} [{low:.5f}, {high:.5f}]")
    report = dict(
        bands=RINGS,
        measures=["power", "transfer", "linked", "rest", "correlation", "relative_error"],
        reference=reference,
        results=records,
        images=1000,
        bootstrap_draws=10000,
    )
    (FEATURES.parents[1] / "spectra_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


@torch.no_grad()
def collect(name: str, effort: int | None, label: str | None) -> None:
    """Reproduce the full ordered benchmark and run AR09's spectrum measurement on the CPU."""
    from paired_features import COUNT, QUALITY_BATCH_SIZE, predictor, real_pixels

    start = time.monotonic()
    target = real_pixels("cpu")
    if name == "bilinear":
        if effort is not None or label is not None:
            raise ValueError("The direct reference has no model or sampler settings")
        tag = name
        meta = json.loads((DESTINATION / "bilinear_1k.json").read_text())
        settings, expected_psnr = meta, meta["psnr"]

        def direct(indices: torch.Tensor) -> torch.Tensor:
            """[B] CPU indices to RGB bytes [B,3,1024,1024] enlarged from the 512px source."""
            return torch.stack([(rgb_baseline(i) * 255).round().byte() for i in indices.tolist()])

        predict = direct
    else:
        predict, tag, info = predictor(name, effort, label)
        settings, expected_psnr = info["settings"], info["reference_psnr"]
    directory = (
        "model" if tag == "0000_short4" else "bilinear" if name == "bilinear" else f"variants/{tag}"
    )
    selected = {row[0] for row in EXAMPLES}
    checks = 0
    moments = []
    psnr = []

    def measure(first: torch.Tensor, second: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Two CPU uint8 RGB [B,3,1024,1024] batches to [B,16,3] luma moments and [B] PSNR."""
        first, second = first.float() / 255, second.float() / 255
        mse = (first.double() - second.double()).square().mean((1, 2, 3)).clamp_min(1e-12)
        return statistics(first, second), -10 * mse.log10()

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for offset in range(0, COUNT, QUALITY_BATCH_SIZE):
            batch = torch.arange(offset, min(offset + QUALITY_BATCH_SIZE, COUNT))
            prediction = predict(batch).cpu()
            truth = target(batch)
            for position, index in enumerate(batch.tolist()):
                if index not in selected:
                    continue
                file = DESTINATION / directory / f"{index:04d}.png"
                if file.exists():
                    torch.testing.assert_close(
                        prediction[position], (pixels(file) * 255).round().byte(), rtol=0, atol=0
                    )
                    checks += 1
            if pending is not None:
                record, accuracy = pending.result()
                moments.append(record)
                psnr.append(accuracy)
            pending = pool.submit(measure, prediction, truth)
        if pending is None:
            raise ValueError("No photos")
        record, accuracy = pending.result()
        moments.append(record)
        psnr.append(accuracy)
    if (DESTINATION / directory).exists() and checks != len(EXAMPLES):
        raise ValueError(f"Incomplete gallery verification {checks}")
    measured = torch.cat(psnr).mean().item()
    if abs(measured - expected_psnr) > 1e-4:
        raise ValueError(f"PSNR mismatch {measured} vs {expected_psnr}")
    file = FEATURES / f"{tag}_moments.npy"
    save(file, moments)
    report = dict(
        tag=tag,
        settings=settings,
        images=COUNT,
        gallery_reproduced=checks,
        psnr=measured,
        reference_psnr=expected_psnr,
        seconds=time.monotonic() - start,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
    )
    file.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(tag, measured, checks, round(report["seconds"], 2), flush=True)
    display({tag: np.load(file)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "methods",
        nargs="*",
        help="Full-set paired method tags. Omit for the eight gallery examples.",
    )
    parser.add_argument(
        "--collect", help="Collect a fresh full-set evaluation for this run ID or bilinear."
    )
    parser.add_argument("--effort", type=int)
    parser.add_argument("--label")
    parser.add_argument("--intervals", action="store_true", help=report_intervals.__doc__)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.intervals and not args.methods:
        parser.error("Choose at least one full-set method for intervals")
    if args.collect:
        if args.methods:
            parser.error("Choose either collecting a new run or reading existing methods")
        collect(args.collect, args.effort, args.label)
        return
    if args.methods:
        results = {}
        for tag in args.methods:
            if not tag or Path(tag).name != tag:
                raise ValueError(tag)
            file = FEATURES / f"{tag}_moments.npy"
            metadata = json.loads(file.with_suffix(".json").read_text())
            if hashlib.sha256(file.read_bytes()).hexdigest() != metadata["sha256"]:
                raise ValueError(f"Spectral measurements changed for {tag}")
            values = np.load(file)
            if values.shape != (1000, 16, 3) or not np.isfinite(values).all():
                raise ValueError(file)
            results[tag] = values
        print("Full Axis v1 1k")
    else:
        results = gallery()
        print("Eight gallery photos only")
    print("Brightness fluctuation power relative to target / correlation with target")
    display(results)
    if args.intervals:
        report_intervals(results)


if __name__ == "__main__":
    main()
