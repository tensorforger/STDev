"""Compare the production RGB DiT with AR9 at equal training time and at equal updates."""

import argparse
import sys
from pathlib import Path

import torch

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, RESEARCH_OUTPUTS_DIRECTORY
from stdev.pipelines.vae.selection import write_json
from stdev.training.run_paths import training_run_paths

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
import generation_reference as reference

ARCHIVE = RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / "learnability"
TIMED_REFERENCE = ARCHIVE / "comparisons" / "flux2-kvae-0075-0082-seed911"


def check_protocol(record: dict, point: dict, seed: int) -> None:
    """Verify the common AR9 protocol before using an archived score."""
    expected = dict(seed=seed, batch=192, ema=0.999, euler_steps=24, sampling_seed=810)
    if any(record[key] != value for key, value in expected.items()):
        raise ValueError(f"Different DiT settings for seed {seed}")
    if record.get("guidance") is not None or record.get("hff") is not None:
        raise ValueError("Both comparisons require unguided sampling without HFF")
    if (point["samples"], point["sampling_seed"], point["shift"]) != (3925, 810, 1.0):
        raise ValueError("Different sampling protocol")
    if seed == 910 and point["steps"] != 15136:
        raise ValueError("Expected the fixed-update screen")
    if seed == 911 and (
        point["minute"] != 30
        or not 1800 <= point["training_seconds"] < 1810
        or record["parameters"] != 21924992
    ):
        raise ValueError("Expected a complete 30-minute DiT trajectory")


def own_reference(folder: Path, record: dict, point: dict) -> float:
    """Validate archived distances or recompute FID against this VAE's own reconstructions."""
    if folder.parent == TIMED_REFERENCE:
        archived = reference.read(folder / "generation_reference.json")
        result = next(row for row in archived["points"] if row["minute"] == 30)
        if (
            archived["name"] != folder.name
            or archived["seed"] != record["seed"]
            or archived["weights"] != record["initial_sha256"]
            or result["draws"] != point["draw"]
            or result["steps"] != point["steps"]
            or abs(result["fid"] - point["fid"]) > 0.00015
            or abs(archived["roundtrip"] - record["roundtrip"]["fid"]) > 0.00015
        ):
            raise ValueError(f"Inconsistent archived reference for {folder.name}")
        return result["own"]

    order = torch.randperm(reference.SAMPLES, generator=torch.Generator().manual_seed(710))
    target = reference.labels(reference.VALIDATION)[order]
    original = torch.load(reference.FEATURES, map_location="cpu", mmap=True, weights_only=True)
    photos = reference.moments(original["real"][order, None])
    measurements = []
    for tag, row in (("roundtrip", record["roundtrip"]), ("30min", point)):
        features = reference.batch(folder / f"{tag}_features.pt", target)
        statistics = reference.moments(features[:, None])
        if abs(reference.distance(photos, statistics) - row["fid"]) > 0.00015:
            raise ValueError(f"Could not reproduce {folder.name} {tag} FID")
        measurements.append(statistics)
    return reference.distance(*measurements)


@torch.inference_mode()
def compare(run: str) -> dict:
    """Match both seeds independently, preserving the different 30-minute update counts."""
    local = training_run_paths(run).benchmarks
    result = {}
    for seed in (910, 911):
        scores = {}
        initial = set()
        draws = {}
        folders = {
            "flux2": (ARCHIVE if seed == 910 else TIMED_REFERENCE) / "flux2",
            "kvae": (ARCHIVE / "quick" if seed == 910 else TIMED_REFERENCE) / "kvae",
            "0133": local / f"0133_{seed}",
            "production": local / f"production_{seed}",
        }
        for name, folder in folders.items():
            record = reference.read(folder / "metrics.json")
            if record.get("smoke") or record.get("vae", record.get("name")) != folder.name:
                raise ValueError(f"Incorrect input for {folder}")
            if seed == 910:
                point = record["points"][0] if name == "flux2" else record.get("matched", record)
            else:
                point = record["points"][-1]
            check_protocol(record, point, seed)
            initial.add(record["initial_sha256"])
            if draws.setdefault(point["steps"], point["draw"]) != point["draw"]:
                raise ValueError(f"Training draws differ for {name} at {point['steps']}")
            row = dict(
                steps=point["steps"],
                fid=point["fid"],
                kid=point["kid"],
                class_accuracy=point["class_accuracy"],
            )
            if seed == 911:
                row.update(
                    training_seconds=point["training_seconds"],
                    roundtrip=record["roundtrip"]["fid"],
                    fid_to_roundtrip=own_reference(folder, record, point),
                    validation_velocity_mse=point["velocity_mse"]["validation"],
                )
            scores[name] = row
            print(seed, name, row, flush=True)
        if len(initial) != 1 or any(
            scores[a]["steps"] != scores[b]["steps"]
            for a, b in (("flux2", "kvae"), ("0133", "production"))
        ):
            raise ValueError(f"Invalid matched comparison for seed {seed}")
        result[seed] = dict(initial_sha256=initial.pop(), draws=draws, scores=scores)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-probe", default="vae_rgb_dit_v1")
    args = parser.parse_args()
    result = compare(args.rgb_probe)
    output = BENCHMARK_OUTPUTS_DIRECTORY / "steppe_vae" / f"{args.rgb_probe}_references.json"
    output.parent.mkdir(exist_ok=True, parents=True)
    write_json(output, result)


if __name__ == "__main__":
    main()
