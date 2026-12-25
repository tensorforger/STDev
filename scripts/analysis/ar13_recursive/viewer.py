"""Regenerate the portable AR13 progress view from immutable score records."""

import argparse
import fcntl
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

PHASE = "ar13_recursive"
SOURCE = RESEARCH_DIRECTORY / PHASE
RUNS = RESEARCH_OUTPUTS_DIRECTORY / PHASE
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from table import deployment_label
from zoom_summary import summarize as zoom_statistics


def read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def summarize() -> dict:
    """Keep short runs and complete replays on independent scales."""
    trials = []
    scores = {}
    cases = sorted(OUTPUT.glob("*/*/*/*.json"))
    for path in sorted((SOURCE / "runs").glob("run_*.py")):
        plan = load_run(path).plan
        directory = RUNS / plan.name
        report = read(directory / "training.json")
        phase = "planned"
        if (directory / "plan.json").exists():
            phase = "started"
        if (directory / "preflight.json").exists():
            phase = "training"
        if report:
            phase = "evaluating"
        if (directory / "benchmark/metrics.json").exists():
            phase = "complete"
        milestones = {}
        if plan.task == "upscaler" and plan.options.get("milestones"):
            for tag, step in {**plan.options["milestones"], "ema": plan.steps}.items():
                weights = directory / "checkpoints" / f"upscaler_{tag}.safetensors"
                milestones[tag] = dict(step=step, saved=weights.is_file())
        trials.append(
            dict(
                n=plan.number,
                name=plan.label,
                parent=plan.parent,
                source=plan.source,
                size=plan.size,
                calls=plan.calls,
                task=plan.task,
                phase=phase,
                steps=plan.steps,
                seconds=report.get("seconds"),
                lr=plan.rate,
                active=report.get("active"),
                peak=report.get("peak_gib"),
                **(
                    dict(
                        snapshots=milestones,
                        start_upscaler=plan.upscaler,
                        start_weights=plan.options.get("upscaler_weights", "ema"),
                        mixed_start=bool(plan.options.get("average")),
                    )
                    if milestones
                    else {}
                ),
            )
        )
        cases.extend((directory / "benchmark").glob("*.json"))
    for file in cases:
        if file.name == "metrics.json" or not file.is_file():
            continue
        result = read(file)
        if "route" not in result or "patch_fid" not in result:
            continue
        data = {
            key: result.get(key)
            for key in (
                "count",
                "dataset",
                "patch_fid",
                "fid",
                "p95_ms",
                "seconds",
                "rgb_mae",
                "color_bias",
                "flat_truth_rms_levels",
                "boundary_ratio_64",
                "psnr",
                "alex_lpips",
                "latency_ms",
                "workspace_mib",
                "flat_rms_levels",
                "phase_rms_levels",
                "boundary_ratio_16",
                "color_shift_32",
            )
        }
        origin = result["route"]
        if origin["factor"] == 1:
            origin["size"] = 0
            origin["upscaler"] = None
        if origin["source"] == "ay":
            origin["calls"] = 0
            origin["translator"] = None
        if result["count"] == 1000:
            sensitivity = read(OUTPUT / "paired" / result["dataset"] / file.name)
            if sensitivity:
                data["local_se"] = sensitivity["patch_fid_local_se"]
                data["lpips_better"] = sensitivity["alex_lpips_improved_fraction"]
                data["psnr_better"] = sensitivity["psnr_improved_fraction"]
        identity = (data["dataset"], data["count"], json.dumps(origin, sort_keys=True))
        scores[identity] = dict(**data, **origin)
    return dict(
        created=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        scores=list(scores.values()),
        trials=trials,
        comparison=(OUTPUT / "compare.html").is_file(),
        generated=(OUTPUT / "generated.html").is_file(),
        generated_pairs=read(OUTPUT / "generated_pairs.json") or [],
        registered=read(OUTPUT / "detail_pairs.json") or [],
        texture=[
            dict(title=title, **record)
            for title, file in (
                ("Local contrast test", "texture20.json"),
                ("Restoration test", "texture19.json"),
                ("Long course", "texture18_initial.json"),
            )
            if (record := read(OUTPUT / file))
        ],
        propagation=read(OUTPUT / "propagation_pairs.json") or [],
        recovery=[
            dict(
                label=record.get("label", "final"), dataset=record["dataset"], cases=record["cases"]
            )
            for path in sorted(OUTPUT.glob("recovery_*.json"))
            if (record := read(path)) and "cases" in record
        ],
        handoffs=[
            row
            for path in sorted(OUTPUT.glob("handoff_*.json"))
            for row in read(path)
            if isinstance(row, dict) and "effects" in row
        ],
        zoom=(OUTPUT / "zoom.html").is_file(),
        center=[
            row for scale in (2, 4, 8, 16) for row in zoom_statistics(["reference", "final"], scale)
        ],
        uncertainty=[
            dict(
                label=deployment_label(file.stem.rsplit("_", 1)[0].removesuffix("_holdout")),
                **entry,
            )
            for suffix in ("legacy", "sensitivity")
            for file in sorted(OUTPUT.glob(f"*_{suffix}.json"))
            for entry in read(file)
            if isinstance(entry, dict) and "patch_fid_local_se" in entry
        ],
        resampling=[
            dict(
                label=deployment_label(path.parent.name),
                spec=value["identity"]["spec"],
                scores=value["scores"],
                count=len(value["values"]),
            )
            for path in sorted(OUTPUT.glob("resampling/*/*.json"))
            if "scores" in (value := read(path))
        ],
        public=[
            dict(
                label=deployment_label(path.parent.parent.name),
                **{k: v for k, v in row.items() if k not in ("files", "runtime")},
            )
            for split in ("axis_v1_1k_recursive", "taiga_holdout_4klsdb_1k")
            for path in sorted(OUTPUT.glob(f"*/{split}/*.json"))
            if "spec" in (row := read(path)) and row.get("count") == 1000
        ],
        controls=[
            dict(
                case=control["case"],
                label=deployment_label(path.parents[1].name),
                count=len(control["indices"]),
                levels=control["settings"],
                monotone=control["monotonic_fraction"],
                response=control["mean_response"],
                guidance=control["guidance_response"],
            )
            for path in sorted(OUTPUT.glob("controls/*/*/*.json"))
            if "case" in (control := read(path))
        ],
        projections=[
            dict(
                spec=value["spec"],
                label=path.parent.name,
                scores=value["scores"],
                count=len(value["scenes"]),
            )
            for path in sorted(OUTPUT.glob("projection/*/*.json"))
            if "scores" in (value := read(path))
        ],
        alpha=[read(path) for path in sorted(OUTPUT.glob("alpha/*.json"))],
        status=read(OUTPUT / "note.json"),
        selection=read(OUTPUT / "selection_r19.json") or read(OUTPUT / "selection.json"),
        calibrated=read(OUTPUT / "weights.json"),
        qualification=read(OUTPUT / "qualification.json"),
    )


def archived() -> dict:
    """Rebuild the final numbers from repository tables when the training machine is gone."""
    values = read(SOURCE / "diagnostics.json")
    scores = read(SOURCE / "results.json")
    training = read(SOURCE / "training.json")
    if not scores or not training or not values:
        raise FileNotFoundError("Missing AR13 tables. Use the live viewer on a training machine.")
    values["zoom"] = (OUTPUT / "zoom.html").is_file()
    return dict(
        **values,
        scores=scores,
        trials=training,
        comparison=(OUTPUT / "compare.html").is_file(),
        generated=(OUTPUT / "generated.html").is_file(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Use repository tables, without local training outputs",
    )
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    html = Path(__file__).with_name("viewer.html").read_text()
    with (OUTPUT / "viewer.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        content = json.dumps(
            archived() if args.archive else summarize(),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        rendered = html.replace("__AR13_DATA__", content.replace("<", "\\u003c"))
        path = OUTPUT / ("archived.html" if args.archive else "recursive.html")
        pending = path.with_suffix(".partial")
        pending.write_text(rendered)
        pending.replace(path)
        print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
