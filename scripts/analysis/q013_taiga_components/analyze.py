"""Audit fixed examples and estimate paired changes for the Taiga component comparison."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ar12_taiga"))
from paired import DATASETS, ROOT, Distribution, estimate

QUESTION = "q013_taiga_components"
TRAINING = RESEARCH_OUTPUTS_DIRECTORY / QUESTION
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / QUESTION
SOURCES = ("h3", "flux")
PRIMARY = ("original", "translator", "decoder", "joint")
ARMS = (*PRIMARY[1:], "translator_fast")
PAIRS = (*PRIMARY, "translator_fast", "separate", "joint_translator", "joint_decoder")
METRICS = ("psnr", "alex_lpips", "color_shift_32", "rgb_mae")
SEED = 917


def audit(source: str) -> dict:
    """Require exactly the same initialization, data stream, LR schedule and random draws."""
    summaries = {}
    reference = None
    for arm in ARMS:
        folder = TRAINING / f"{source}_{arm}"
        training = json.loads((folder / "training.json").read_text())
        plan = json.loads((folder / "plan.json").read_text())["plan"]
        if plan.pop("arm") != arm or plan["source"] != source or training["steps"] != 5600:
            raise ValueError((source, arm))
        peak = plan.pop("rate")
        if peak != (2e-5 if arm == "translator_fast" else 6e-6):
            raise ValueError(peak)
        fields = (
            "initial",
            "initial_rng",
            "final_rng",
            "steps",
            "samples",
            "pixels",
            "inputs",
            "order",
            "updates_per_geometry",
            "samples_per_source",
        )
        matched = {field: training[field] for field in fields}
        matched["plan"] = plan
        matched["schedule"] = [
            (point["steps"], round(point["lr"] / peak, 10)) for point in training["trace"]
        ]
        if reference is None:
            reference = matched
        for key, expected in reference.items():
            if matched[key] != expected:
                raise ValueError((source, arm, key, matched[key], expected))
        changed = {
            part for part, value in training["initial"].items() if value != training["final"][part]
        }
        expected = {"critic", "translator", "decoder"}
        if arm == "decoder":
            expected.remove("translator")
        if arm.startswith("translator"):
            expected.remove("decoder")
        if changed != expected:
            raise ValueError((source, arm, changed))
        summaries[arm] = dict(
            rate=peak,
            active=training["active"],
            seconds=training["seconds"],
            peak_gib=training["peak_gib"],
            final=training["final"],
        )
    return dict(**reference, arms=summaries)


def load_series(folder: Path, name: str) -> dict[str, np.ndarray]:
    """Keep each image intact, including the sixteen correlated patch features."""
    partials = load_file(folder / "influence" / (name + ".safetensors"))
    series = {"patch_fid": partials["influence"]}
    with safe_open(folder / (name + ".safetensors"), framework="numpy") as file:
        for metric in METRICS:
            series[metric] = file.get_tensor(metric).astype(np.float64)
    if any(values.shape != (1000,) or not np.isfinite(values).all() for values in series.values()):
        raise ValueError(name)
    return series


def contrast(rows: dict, series: dict, coefficients: dict[str, int]) -> dict:
    """Signed linear combination of paired outcomes, with local sensitivity for patch FID."""
    report = {"coefficients": coefficients}
    for metric in ("patch_fid", *METRICS):
        value = sum(rows[key][metric] * factor for key, factor in coefficients.items())
        samples = sum(series[key][metric] * factor for key, factor in coefficients.items())
        entry = dict(difference=value, se=float(samples.std(ddof=1) / math.sqrt(len(samples))))
        if metric != "patch_fid":
            if not math.isclose(float(samples.mean()), value, abs_tol=1e-7):
                raise ValueError((metric, float(samples.mean()), value))
            if len(coefficients) == 2:
                entry["improved"] = int(
                    np.count_nonzero(samples > 0 if metric == "psnr" else samples < 0)
                )
        report[metric] = entry
    return report


def analyze(source: str, dataset: str, primary: bool, available: bool) -> dict:
    """Reconstruct every FID from its ordered features and compare models at a common seed."""
    folder = OUTPUT / DATASETS[dataset]
    training = audit(source)
    pairs = PRIMARY if primary else PAIRS
    wanted = {pair: f"{source}_{pair}_{SEED}" for pair in pairs}
    real = None
    common = None
    rows = {}
    series = {}
    for pair, name in wanted.items():
        path = folder / (name + ".json")
        if available and pair not in PRIMARY and not path.exists():
            continue
        record = json.loads(path.read_text())
        if record["source"] != source or record["pair"] != pair:
            raise ValueError(name)
        fields = (
            "dataset",
            "source",
            "seed",
            "count",
            "hff",
            "codes_sha256",
            "alignment_sha256",
            "noise",
            "sampler",
            "precision",
            "parameters",
            "weights",
            "final_rng",
        )
        settings = {field: record[field] for field in fields}
        if common is None:
            common = settings
        if settings != common:
            raise ValueError((name, settings, common))
        if common["alignment_sha256"] != training["initial"]["alignment"]:
            raise ValueError("Native alignment differs")
        for component in ("translator", "decoder"):
            arm = record[component]
            state = training["initial"] if arm == "original" else training["arms"][arm]["final"]
            if record[component + "_sha256"] != state[component]:
                raise ValueError((name, component))
        if not (folder / "influence" / (name + ".safetensors")).is_file():
            if real is None:
                real = Distribution.from_samples(
                    load_file(ROOT / folder.name / "real.safetensors")["features"]
                )
            estimate(folder, name, real, 0.0)
        rows[pair] = {
            key: value for key, value in record.items() if key not in common and key != "times_ms"
        }
        series[pair] = load_series(folder, name)
    differences = {}
    for first, second in [
        *(("original", pair) for pair in pairs if pair != "original"),
        *((pair, "joint") for pair in pairs if pair not in ("original", "joint")),
        ("decoder", "translator"),
        ("translator", "translator_fast"),
        ("translator", "joint_translator"),
        ("decoder", "joint_decoder"),
        ("translator", "separate"),
        ("decoder", "separate"),
    ]:
        if second in rows and first in rows:
            differences[f"{first}_to_{second}"] = contrast(rows, series, {first: -1, second: 1})
    interaction = contrast(
        rows, series, {"translator": 1, "decoder": 1, "original": -1, "joint": -1}
    )
    result = dict(
        settings=common,
        training=training,
        scores=rows,
        comparisons=differences,
        extra_patch_fid_gain=interaction["patch_fid"],
    )
    output = OUTPUT / f"{source}_{dataset}{'_primary' if primary else ''}.json"
    temporary = output.with_suffix(".partial")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=(*SOURCES, "both"), default="both")
    parser.add_argument("--dataset", choices=(*DATASETS, "both"), default="both")
    parser.add_argument("--primary", action="store_true")
    parser.add_argument(
        "--available", action="store_true", help="Allow missing optional comparisons"
    )
    args = parser.parse_args()
    for dataset in DATASETS if args.dataset == "both" else [args.dataset]:
        for source in SOURCES if args.source == "both" else [args.source]:
            report = analyze(source, dataset, args.primary, args.available)
            print(dataset, source)
            for key, scores in report["scores"].items():
                print(
                    key, *(f"{scores[m]:.6f}" for m in ("patch_fid", "fid", "psnr", "alex_lpips"))
                )
            print("Joint gain above additive", report["extra_patch_fid_gain"], flush=True)


if __name__ == "__main__":
    main()
