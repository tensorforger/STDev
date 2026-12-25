"""Check the live experiment lineage and preserve compact results and diagnostics for a fresh checkout."""

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from safetensors import safe_open

from stdev.benchmark.run_files import load_run

sys.path.insert(0, str(Path(__file__).resolve().parent))
from viewer import RUNS, SOURCE, archived, read, summarize

CODEC = "7937691c22d6f497a2f01db334bba8b48de4cc266cd94b6921d74675ea41b375"


def digest(data: dict) -> str:
    """Stable fingerprint including the data order, parent numbers and sampler."""
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def plan_for(number: int) -> tuple[dict, set[str]]:
    """Identify the permitted trainable components independently from the training output."""
    path = SOURCE / f"runs/run_{number:04d}.py"
    plan = load_run(path).plan
    parts = set()
    if plan.train_translation:
        parts.add("translator")
    if plan.train_upscale:
        parts.add("upscaler")
    if (
        plan.train_translation
        and plan.trainer in ("coupled_v11", "ablation_v17")
        and "peer" in plan.options
    ):
        parts.add("peer")
    return json.loads(json.dumps(asdict(plan))), parts


def check_files(directory: Path, parts: set[str], spec: dict) -> None:
    """Verify both expected files when raw weights were requested and all EMA files otherwise."""
    for part in parts:
        tag = "translator_peer" if part == "peer" else part
        points = {"ema": spec["steps"], **spec["options"].get("milestones", {})}
        if spec["options"].get("save_raw", True):
            points["raw"] = spec["steps"]
        for kind, step in points.items():
            path = directory / "checkpoints" / f"{tag}_{kind}.safetensors"
            with safe_open(path, framework="np") as handle:
                data = json.loads(handle.metadata()["ar13"])
                if (
                    data["step"] != step
                    or data["plan"]["number"] != spec["number"]
                    or data["part"] != ("translator" if part == "peer" else part)
                    or data["weights"] != ("peer_" if part == "peer" else "") + kind
                ):
                    raise ValueError(path)
                if not any(k.startswith("stats.") for k in handle.keys()):
                    raise ValueError(f"Missing calibration in {path}")


def changes(before: dict, after: dict, parts: set[str]) -> None:
    if before.keys() != after.keys() or before["ayvae"] != CODEC or after["ayvae"] != CODEC:
        raise ValueError("Frozen decoder fingerprint changed")
    actual = {k for k, v in after.items() if v != before[k]}
    if actual != parts:
        raise ValueError((actual, parts))


def verify(run: dict, live: bool) -> None:
    number = run["n"]
    spec, parts = plan_for(number)
    if live:
        folder = RUNS / f"run_{number:04d}"
        trial = read(folder / "training.json")
        preflight = read(folder / "preflight.json")
        original = read(folder / "plan.json")
        result = read(folder / "benchmark/metrics.json")
        if spec != original or digest(spec) != digest(original):
            raise ValueError((number, "Plan changed"))
        if trial["initial"] != preflight["initial"] or preflight["active"] != trial["active"]:
            raise ValueError((number, "Initialization mismatch"))
        if trial["steps"] != spec["steps"] or trial["trace"][-1]["step"] != spec["steps"]:
            raise ValueError((number, "Step count mismatch"))
        if result["count"] != spec["count"] or len(result["results"]) != (len(spec["tests"]) or 1):
            raise ValueError((number, "Benchmark incomplete"))
        check_files(folder, parts, spec)
        run.update(
            plan_sha256=digest(spec),
            tests=len(result["results"]),
            **{
                k: trial[k]
                for k in (
                    "initial",
                    "final",
                    "order",
                    "samples",
                    "samples_per_input",
                    "steps_per_bucket",
                    "pixels",
                )
            },
        )
    if run["plan_sha256"] != digest(spec) or run["steps"] != spec["steps"]:
        raise ValueError((number, "Cannot reproduce plan"))
    changes(run["initial"], run["final"], parts)
    if (
        sum(run["samples_per_input"].values()) != run["samples"]
        or sum(run["steps_per_bucket"].values()) != run["steps"]
        or run["pixels"] != run["samples"] * spec["crop"] ** 2
    ):
        raise ValueError((number, "Sample accounting"))
    if run["seconds"] <= 0 or run["peak"] <= 0 or run["tests"] != (len(spec["tests"]) or 1):
        raise ValueError(number)


def route(row: dict) -> tuple:
    return tuple(
        row[k] for k in ("dataset", "count", "source", "calls", "size", "factor", "variant", "seed")
    )


def validate(data: dict, live: bool, partial: bool) -> None:
    runs = data["trials"]
    approved = {}
    for row in runs:
        if row["phase"] != "complete":
            if partial:
                continue
            raise ValueError((row["n"], row["phase"]))
        verify(row, live)
        approved[row["n"]] = row
    if not partial and set(approved) != set(range(len(list((SOURCE / "runs").glob("run_*.py"))))):
        raise ValueError("Numbered runs missing")
    seen = set()
    controls = {
        route(x) for x in data["scores"] if x["translator"] is None and x["upscaler"] is None
    }
    missing = set()
    for row in data["scores"]:
        fields = route(row)
        identity = (*fields, row["translator"], row["upscaler"], row["weights"])
        if identity in seen:
            raise ValueError(identity)
        seen.add(identity)
        if fields not in controls:
            missing.add(fields)
        if not all(
            math.isfinite(row[k]) and row[k] > 0
            for k in ("patch_fid", "fid", "psnr", "alex_lpips", "latency_ms")
        ):
            raise ValueError(row)
        for part in ("translator", "upscaler"):
            number = row[part]
            if number is None or (partial and number not in approved):
                continue
            run = approved[number]
            peer = part == "translator" and row["weights"].startswith("peer_")
            key = "peer" if peer else part
            if run["initial"].get(key) == run["final"].get(key):
                raise ValueError((identity, "Checkpoint was not trained"))
            if part == "translator":
                target = plan_for(number)[0]["options"]["peer"] if peer else run
                if row["source"] != target["source"] or row["calls"] != target.get(
                    "calls", run["calls"]
                ):
                    raise ValueError((identity, "Mismatched translator"))
            if part == "upscaler" and row["size"] != run["size"]:
                raise ValueError((identity, "Mismatched upscaler"))
    print(
        len(approved),
        "complete runs,",
        round(sum(v["seconds"] for v in approved.values()) / 3600, 2),
        "GPU training hours,",
        len(seen),
        "research routes,",
        len(controls),
        "controls,",
        len(data["public"]),
        "public routes",
        "and",
        len(missing),
        "missing controls",
        flush=True,
    )
    if missing:
        print("Missing controls", sorted(missing)[:12])
        if not partial:
            raise ValueError("All research scores need a matched control")


def encode(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def preserve(data: dict) -> None:
    """The archive is numeric and regenerates the viewer without source weights or benchmark photos."""
    groups = {
        "training": data["trials"],
        "results": sorted(
            data["scores"],
            key=lambda x: (route(x), str(x["translator"]), str(x["upscaler"]), x["weights"]),
        ),
    }
    for label, items in groups.items():
        dest = SOURCE / (label + ".json")
        payload = "[\n" + ",\n".join("  " + encode(v) for v in items) + "\n]\n"
        pending = dest.with_suffix(".pending")
        pending.write_text(payload)
        pending.replace(dest)
    diagnostics = {
        k: v for k, v in data.items() if k not in ("scores", "trials", "comparison", "generated")
    }
    path = SOURCE / "diagnostics.json"
    pending = path.with_suffix(".pending")
    pending.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    pending.replace(path)
    restored = archived()
    validate(restored, False, False)
    if restored["scores"] != groups["results"] or restored["trials"] != groups["training"]:
        raise ValueError("Saved records differ")


def main() -> None:
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--archive", action="store_true", help="Check the repository copy without local models"
    )
    actions.add_argument(
        "--write", action="store_true", help="Record checked tables in the phase directory"
    )
    actions.add_argument(
        "--partial", action="store_true", help="Check completed runs during the search"
    )
    args = parser.parse_args()
    data = archived() if args.archive else summarize()
    validate(data, not args.archive, args.partial)
    if args.write:
        preserve(data)


if __name__ == "__main__":
    main()
