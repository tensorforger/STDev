"""Compare complete five-output AR11 recipes using measured Axis scores and their shared training ancestry."""

import argparse
import hashlib
import json
import re
import sys
from functools import cache
from pathlib import Path

from safetensors import safe_open

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from cost import ROOT, Stage, cost, training

OUTPUTS = ("full", "medium", "tiny", "qwen", "flux")
BASELINE = ("0009", "0013", "0015", "0020", "0022")
PROJECTION = ANALYSIS_OUTPUTS_DIRECTORY / "ar11_ayvae" / "readout"


@cache
def full_digest(stage: Stage) -> str:
    """Identify the exact full-size path, independent of the two compact networks in the file."""
    file = ROOT / f"run_{stage.run}" / "checkpoints" / f"{stage.checkpoint}.safetensors"
    digest = hashlib.sha256()
    with safe_open(file, framework="numpy") as state:
        keys = sorted(key for key in state.keys() if key.startswith("100."))
        if not keys:
            raise ValueError(f"No independent full-size path in {file}")
        for key in keys:
            value = state.get_tensor(key)
            digest.update(repr((key, value.shape, value.dtype.str)).encode())
            digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def full_origin(stage: Stage) -> Stage:
    """Only charge the full path through its last update when later stages keep it frozen."""
    record = training(stage.run)
    if record.get("schedule") == "refinement":
        parent = record["parent"].removeprefix("run_")
        earliest = full_origin(Stage(parent, record.get("parent_weights", "model")))
    elif record.get("schedule") == "sequential":
        earliest = Stage(stage.run, "minute_05")
    else:
        return stage
    if stage != earliest and full_digest(stage) != full_digest(earliest):
        raise ValueError(f"Full path changed between {earliest} and {stage}")
    return earliest


def load_score(specification: str, task: str) -> tuple[Stage, dict, dict | None]:
    """Resolve RUN[:EFFORT][/LABEL] and verify it is a complete evaluation of the right task."""
    match = re.fullmatch(r"(\d{4})(?::(\d+))?(?:/([A-Za-z0-9][A-Za-z0-9_.-]*))?", specification)
    if not match:
        raise ValueError(f"Expected RUN[:EFFORT][/LABEL], got {specification}")
    run, effort, label = match.groups()
    source = task if task in ("qwen", "flux") else "low"
    folder = ROOT / f"run_{run}" / "benchmark"
    fit = None
    projection = re.fullmatch(r"(target|readout)([12])(?:_(05|15))?", label or "")
    covariance = re.fullmatch(r"covariance_(linear|half|matched)(?:_(05|15))?", label or "")
    if covariance:
        strength, minute = covariance.groups()
        checkpoint = f"minute_{minute}" if minute else "model"
        base = PROJECTION / f"covariance_{run}_{source}_{checkpoint}"
        fit = json.loads((base / "summary.json").read_text())
        folder = base / strength / "full" / "benchmark"
    elif projection:
        method, calls, minute = projection.groups()
        checkpoint = f"minute_{minute}" if minute else "model"
        if method == "target":
            base = PROJECTION / f"target_{run}_{source}_{checkpoint}"
        else:
            suffix = f"_{checkpoint}" if minute else ""
            base = PROJECTION / f"full_{run}_{source}{suffix}"
        fit = json.loads((base / "summary.json").read_text())
        folder = base / fit["selected"][calls] / "full" / "benchmark"
    elif label:
        folder /= label
    report = json.loads((folder / "metrics.json").read_text())
    settings = report["settings"]
    expected = dict(
        dataset="axis_v1_1k_ayvae",
        images=1000,
        decoder="ay_rgb_teacher",
        source=source,
        seed=0,
        run=f"run_{run}",
        hff=False,
        reference=None,
    )
    for name, value in expected.items():
        if settings[name] != value:
            raise ValueError(f"{specification} has {name}={settings[name]}, expected {value}")
    rows = [r for r in report["rows"] if effort is None or r["effort"] == int(effort)]
    if len(rows) != 1:
        raise ValueError(f"Choose one available effort for {specification}")
    row = rows[0]
    stage = Stage(run, settings["weights"])
    if task == "full" and row["effort"] == 100 and not fit:
        stage = full_origin(stage)
    score = dict(
        id=specification,
        effort=row["effort"],
        active=row["parameters"],
        checkpoint=settings["weights"],
        training_origin=dict(run=stage.run, checkpoint=stage.checkpoint),
        calls=settings["steps"],
        sampler=settings["sampler"],
        temperature=settings["temperature"],
        shift=settings["shift"],
        patch_fid=row["patch_fid"],
        fid=row["fid"],
        psnr=row["psnr"],
        delta_e=row["chroma_ciede2000"],
        raw_mse=row["raw_latent_mse"],
        sample_ms=row["sample_ms"]["mean"],
    )
    return stage, score, fit


def recipe(specifications: tuple[str, ...]) -> dict:
    stages = []
    calibrations = {}
    scores = {}
    for task, spec in zip(OUTPUTS, specifications, strict=True):
        stage, score, fit = load_score(spec, task)
        stages.append(stage)
        scores[task] = score
        if fit:
            calibrations[stage, fit["source"]] = fit
    if not scores["full"]["active"] > scores["medium"]["active"] > scores["tiny"]["active"]:
        raise ValueError("Check effort order for the three upscaling outputs")
    record = cost(stages)
    record["calibration_minutes"] = sum(fit["total_seconds"] for fit in calibrations.values()) / 60
    record["calibration_evaluations"] = sum(
        fit["image_evaluations"] + fit["verification_evaluations"] for fit in calibrations.values()
    )
    record["ideal_minutes_including_calibration"] = max(
        [record["unlimited_gpu_critical_minutes"]]
        + [
            cost([stage])["unlimited_gpu_critical_minutes"] + fit["total_seconds"] / 60
            for (stage, _), fit in calibrations.items()
        ]
    )
    record["outputs"] = scores
    return record


def compare(choices: dict[str, tuple[str, ...]]) -> dict[str, dict]:
    records = {name: recipe(specifications) for name, specifications in choices.items()}
    baseline = records["baseline"]
    for result in records.values():
        reference = baseline["training_gpu_minutes"]
        total = result["training_gpu_minutes"] + result["calibration_minutes"]
        result["gpu_minutes_with_calibration"] = total
        result["saved_percent"] = 100 * (1 - total / reference)
        for task, score in result["outputs"].items():
            score["change"] = {
                name: score[name] - baseline["outputs"][task][name]
                for name in ("patch_fid", "fid", "psnr", "delta_e", "raw_mse")
            }
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Each output is RUN[:EFFORT][/LABEL], e.g. 0029:20, 0022/early_05, 0019/readout2, 0016/target1_05 or 0056/covariance_half.",
    )
    parser.add_argument(
        "--recipe",
        nargs=6,
        metavar=("NAME", "FULL", "MEDIUM", "TINY", "QWEN", "FLUX"),
        action="append",
        required=True,
    )
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args()
    choices = {"baseline": BASELINE}
    for name, *specifications in arguments.recipe:
        if name in choices:
            parser.error(f"Duplicate name {name}")
        choices[name] = tuple(specifications)
    results = compare(choices)
    if arguments.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    print("| Recipe | GPU min | Saved | Ideal min | " + " | ".join(OUTPUTS) + " |")
    print("|---|---:|---:|---:|" + "---:|" * 5)
    for name, row in results.items():
        quality = " | ".join(f"{r['patch_fid']:.4f}" for r in row["outputs"].values())
        print(
            f"| {name} | {row['gpu_minutes_with_calibration']:.2f} | {row['saved_percent']:.1f}% | "
            f"{row['ideal_minutes_including_calibration']:.2f} | {quality} |"
        )


if __name__ == "__main__":
    main()
