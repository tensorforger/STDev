"""Quantify held-out sampling uncertainty separately for each seed and each deployed VAE."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.vae.model import digest
from stdev.pipelines.vae.selection import write_json
from stdev.training.run_paths import training_run_paths

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "rgba"))
import padding_paired
import paired
import paired_generation
import patch_effect

ROOT = BENCHMARK_OUTPUTS_DIRECTORY / "steppe_vae"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def estimate(
    source: Path,
    prediction: Path,
    real: torch.Tensor,
    generated: torch.Tensor,
    folds: np.ndarray,
    expected: float,
) -> dict:
    """Compare [N,K,2048] reference and generated features in matched groups of K views."""
    if real.shape != generated.shape or real.shape[-1] != 2048:
        raise ValueError("Mismatched Inception features")
    np.testing.assert_array_equal(np.sort(folds.ravel()), np.arange(len(real)))
    values = [
        paired.distance(a, b)
        for a, b in zip(
            paired.omitted(real, folds, False), paired.omitted(generated, folds, False), strict=True
        )
    ]
    if abs(values[0] - expected) >= 0.001:
        raise ValueError(f"{prediction} replay {values[0]} differs from {expected}")
    meta = dict(source=digest(source), predicted=digest(prediction), groups=folds.tolist())
    return dict(meta=meta, full=values[0], omitted=values[1:])


def generated_scores(path: Path, row: dict, rgb: bool) -> dict:
    """Check that the actual generated labels are in the predetermined order before pairing."""
    fake = torch.load(path, weights_only=True, map_location="cpu")
    if rgb:
        source = padding_paired.FEATURES
        actual = torch.load(source, weights_only=True, map_location="cpu")["real"]
        labels = torch.from_numpy(np.load(padding_paired.DATA / "labels.npy"))
        permutation = torch.randperm(len(labels), generator=torch.Generator().manual_seed(710))
        if not torch.equal(labels[permutation], fake["labels"]):
            raise ValueError("Unexpected validation permutation")
        generated = fake["features"][permutation.argsort()]
        groups = padding_paired.split(labels)
        return dict(
            fid=estimate(source, path, actual[:, None], generated[:, None], groups, row["fid"])
        )
    source = paired_generation.DATA
    actual = torch.load(source, weights_only=True, map_location="cpu")
    results = {}
    for key in ("fid", "alpha_fid"):
        real, generated, groups = paired_generation.arrange(actual, fake, key == "alpha_fid")
        results[key] = estimate(source, path, real, generated, groups, row[key])
    return results


def verify_probe(folder: Path, events: Path, report: dict, rgb: bool) -> dict:
    """Audit the DiT checkpoint tensors, generated code shapes and TensorBoard evidence."""
    reader = EventAccumulator(str(events), size_guidance={"scalars": 0}).Reload()
    scalars = {
        tag: {event.step: event.value for event in reader.Scalars(tag)}
        for tag in reader.Tags()["scalars"]
    }

    def check(tag: str, step: int, expected: float) -> None:
        if not math.isclose(scalars[tag][step], expected, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"{folder.name} has inconsistent {tag} at step {step}")

    if report["guidance"] is not None or report["hff"] is not None:
        raise ValueError("Both probes require unguided sampling with HFF disabled")
    if rgb:
        if report["euler_steps"] != 24 or report["matched"]["steps"] != 15136:
            raise ValueError("Unexpected RGB test settings")
        check("matched/fid", 15136, report["matched"]["fid"])
        if [point["minute"] for point in report["points"]] != [5, 10, 15, 20, 25, 30]:
            raise ValueError("Incomplete RGB probe")
        for point in [report["roundtrip"], *report["points"]]:
            for name in (
                "fid",
                "kid",
                "class_accuracy",
                "nearest_cosine",
                "above_09",
                "boundary_ratio",
            ):
                check(f"imagenette/{name}", point.get("steps", 0), point[name])
            for split, levels in point.get("velocity_mse", {}).items():
                for level, value in levels.items():
                    check(f"velocity/{split}_{level}", point["steps"], value)
        checkpoints = [folder / "dit_ema.pt"]
        predictions = [folder / "generated_codes.pt"]
        archive = report["matched"].get("archive_draw_match")
        shape = (3925, 32, 1, 16, 16)
    else:
        stages = ("short", "matched", "timed")
        for stage in stages:
            row = report["results"][stage]
            point = report["training"]["points"][stage]
            if row["steps"] != 24 or row["sampling_seed"] != 810 or row["color_samples"] != 2048:
                raise ValueError("Unexpected layer test settings")
            for name in ("fid", "kid", "alpha_fid", "alpha_kid"):
                check(f"layers/{name}", point["steps"], row[name])
        checkpoints = [folder / f"{stage}.pt" for stage in stages]
        predictions = [folder / stage / "predictions.pt" for stage in stages]
        archive = report.get("archive_draw_match")
        shape = (2368, 48, 16, 16)
    if archive is False:
        raise ValueError("AR9 or AR10 initialization or training draw fingerprint changed")
    for path in checkpoints:
        weights = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if not weights or not all(value.isfinite().all() for value in weights.values()):
            raise ValueError(f"Bad DiT parameters in {path}")
    for path in predictions:
        data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        codes = data if rgb else data["latents"]
        if codes.shape != shape or not codes.isfinite().all():
            raise ValueError(f"Bad prediction cache in {path}")
    return dict(
        archive_draw_match=archive,
        checkpoints=[digest(path) for path in checkpoints],
        predictions=[digest(path) for path in predictions],
        tensorboard_scalars=sum(len(values) for values in scalars.values()),
    )


def validate_probes(run: str, rgb: bool) -> None:
    paths = training_run_paths(run)
    if not paths.training_done.is_file():
        raise ValueError("Run the complete paired DiT benchmark first")
    root = paths.benchmarks
    summary = {}
    for seed in (910, 911):
        records = []
        for name in (("0133" if rgb else "0042"), "production"):
            folder = root / f"{name}_{seed}"
            report = read(folder / "metrics.json")
            if report["smoke"] or report["seed"] != seed or report["hff"] is not None:
                raise ValueError("Different training protocol")
            verified = verify_probe(folder, paths.tensorboard / folder.name, report, rgb)
            if rgb:
                point = report["points"][-1]
                row = point
                feature = folder / "30min_features.pt"
                initial = report["initial_sha256"]
                duration = point["training_seconds"]
            else:
                point = report["training"]["points"]["timed"]
                row = report["results"]["timed"]
                feature = folder / "timed" / "matched_features.pt"
                initial = report["training"]["initial"]
                duration = point["seconds"]
            if row["sampling_seed"] != 810 or duration < 1800:
                raise ValueError("Expected 30 active minutes and uniform sampling seed 810")
            records.append(
                dict(
                    name=name,
                    initial=initial,
                    draw=point["draw"],
                    steps=point["steps"],
                    duration=duration,
                    verified=verified,
                    estimates=generated_scores(feature, row, rgb),
                )
            )
        control, trial = records
        for key in ("initial", "draw", "steps", "duration"):
            if control[key] != trial[key]:
                raise ValueError(f"Different {key} for generation comparison")
        changes = {
            key: paired.compare_fid(control["estimates"][key], trial["estimates"][key])
            for key in control["estimates"]
        }
        print("Generation", run, seed, changes, flush=True)
        summary[str(seed)] = dict(records=records, changes=changes)
    write_json(root / "paired_uncertainty.json", summary)


def reconstruction(name: str) -> dict:
    if name == "0042":
        root = paired.folder(name)
        report = paired.read(root)["rgba"]
    else:
        root = ROOT / Path(name).stem
        report = read(root / "full.json")
    source = paired.FEATURES
    prediction = root / "render_features.npy"
    actual = torch.load(source, weights_only=True, map_location="cpu")
    if actual["sha256"] != paired.DIGEST:
        raise ValueError("Different held-out layers")
    generated = torch.from_numpy(np.load(prediction, mmap_mode="c")).reshape(1024, 8, 2048)
    return estimate(
        source,
        prediction,
        actual["features"].reshape(1024, 8, 2048),
        generated,
        paired.groups(paired.foregrounds()),
        report["metrics"]["native"]["composite_patch_fid"],
    )


def axis_changes(name: str, candidate: str) -> dict:
    """Keep all 16 patches of each photograph together across 20 balanced omissions."""
    reference = BENCHMARK_OUTPUTS_DIRECTORY / "vae_roundtrip_axis_v1_1k" / "production_v1_0133"
    source = reference / "original_features.npy"
    truth = torch.from_numpy(np.load(source, mmap_mode="c"))
    if truth.shape != (1000, 16, 2048):
        raise ValueError("Unexpected Axis reference dimensions")
    for saved, current in zip(
        patch_effect.original_statistics(), patch_effect.moments(truth), strict=True
    ):
        torch.testing.assert_close(saved, current, rtol=0.0005, atol=0.00005)
    folds = np.random.default_rng(patch_effect.SEED).permutation(1000).reshape(20, 50)
    entries = []
    for tag in (name, candidate):
        directory = reference if tag == "0133" else ROOT / Path(tag).stem / "axis"
        features = directory / "patch_features.npy"
        expected = read(directory / "metrics.json")["quality"]["patch_fid"]
        replay = torch.from_numpy(np.load(features, mmap_mode="c"))
        row = estimate(source, features, truth, replay, folds, expected)
        if abs(row["full"] - expected) > 5e-5:
            raise ValueError(f"{tag} patch score drift")
        entries.append(row)
    changes = paired.compare_fid(*entries)
    print("Axis patch FID", candidate, "minus", name, changes, flush=True)
    return dict(control=entries[0], trial=entries[1], changes=changes)


def main() -> None:
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--rgb-probe")
    inputs.add_argument("--layer-probe")
    inputs.add_argument("--bundle")
    parser.add_argument("--baseline", default="0042")
    args = parser.parse_args()
    if args.bundle:
        control = reconstruction(args.baseline)
        trial = reconstruction(args.bundle)
        changes = paired.compare_fid(control, trial)
        print("Native composite FID", args.bundle, "minus", args.baseline, changes, flush=True)
        write_json(
            ROOT / Path(args.bundle).stem / f"native_minus_{Path(args.baseline).stem}.json",
            dict(
                baseline=args.baseline,
                candidate=args.bundle,
                control=control,
                trial=trial,
                changes=changes,
            ),
        )
        reference = "0133" if args.baseline == "0042" else args.baseline
        axis = axis_changes(reference, args.bundle)
        write_json(
            ROOT / Path(args.bundle).stem / f"axis_minus_{Path(reference).stem}.json",
            dict(baseline=reference, candidate=args.bundle, **axis),
        )
    else:
        validate_probes(args.rgb_probe or args.layer_probe, args.rgb_probe is not None)


if __name__ == "__main__":
    main()
