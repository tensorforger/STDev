"""Generate an offline explorer for five-output AR11 recipes and their measured costs."""

import json
import sys
from pathlib import Path

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from cost import Stage, dependencies, training
from recipes import BASELINE, compare, load_score

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar11_ayvae" / "recipe_explorer.html"
FAMILIES = {
    "pruned": (
        "Pruned students + 5 min DMD",
        "Prune the short RF teacher, share each target across two independent students, then refine both with paired distribution matching.",
        ("0053:100", "0053:20", "0053:5"),
    ),
    "pruned25": (
        "Pruned students · 25 min",
        "Stop after the paired loss has decayed. This saves five GPU minutes at the cost of texture, especially on the tiny path.",
        ("0053:100", "0053:20/early_25_e20", "0053:5/early_25_e5"),
    ),
    "pruned15": (
        "Pruned students · 15 min",
        "Stop partway through the same decay. This evaluates the available early checkpoint.",
        ("0053:100", "0053:20/early_15_e20", "0053:5/early_15_e5"),
    ),
    "scratch": (
        "Scratch students + 5 min DMD",
        "Same training schedule as pruning, with newly initialized compact networks. Both start from random weights.",
        ("0052:100", "0052:20", "0052:5"),
    ),
    "short": (
        "Fast RF · 4-call teacher",
        "Use four corrected teacher calls for full-size RF. The two independent compact networks share one-call targets and learn endpoints.",
        ("0029:100", "0029:20", "0029:5"),
    ),
    "shared": (
        "Nested widths · private boundaries",
        "Train three widths together on the four-call base teacher. All widths share attention and feed-forward parameters.",
        ("0033:100", "0033:20", "0033:5"),
    ),
    "long": (
        "Long reference · separate students",
        "Spend 30 minutes on full RF and 30 minutes per compact model. The two compact jobs can run in parallel.",
        BASELINE[:3],
    ),
}
TRANSLATORS = {
    "fit": (
        "Separate · 2 fitted calls",
        "Tune each translator from the base. Fit a small projection to a pair of network calls using training data. No translator RF stage.",
        ("0016/readout2", "0019/readout2"),
    ),
    "fast": (
        "Separate · 5 min RF",
        "Tune each translator for 30 minutes. Use the five-minute checkpoints of the longer RF schedules for one-call inference.",
        ("0020/early_05", "0022/early_05"),
    ),
    "mixed": (
        "Qwen short RF · FLUX.2 direct",
        "Spend five minutes on Qwen RF after tuning. Train FLUX.2 to predict the paired Ay latent directly for higher reconstruction fidelity. Both use a single call.",
        ("0020/early_05", "0058"),
    ),
    "balanced": (
        "Qwen short RF · FLUX.2 adjusted",
        "Use short RF for Qwen. Predict FLUX.2 directly and match the training residuals’ channel covariance with one linear output map. Both take one call.",
        ("0020/early_05", "0058/covariance_matched"),
    ),
    "adjusted": (
        "Qwen fitted · FLUX.2 adjusted",
        "Use two teacher-fitted calls for Qwen. Adjust the direct one-call FLUX.2 translation to match channel covariance on training images.",
        ("0016/readout2", "0058/covariance_matched"),
    ),
    "twomodes": (
        "Qwen fitted at T1 · FLUX.2 fitted at T0",
        "Keep both flow models and fit two calls per source. Fit Qwen to the long teacher and FLUX.2 to real Ay codes.",
        ("0016/readout2", "0019/target2"),
    ),
    "mixedfit": (
        "Qwen fitted · FLUX.2 direct",
        "Keep two fitted Qwen calls for texture. Use one direct FLUX.2 prediction for higher reconstruction fidelity.",
        ("0016/readout2", "0058"),
    ),
    "joint": (
        "Shared · 2 fitted calls",
        "Train one shared model on alternating Qwen and packed FLUX.2 batches. Each source gets its own fitted output.",
        ("0044/readout2", "0044/readout2"),
    ),
    "linear": (
        "Separate · 1 fitted call, zero noise",
        "Fit a deterministic output projection to real Ay codes on top of each separately tuned flow model.",
        ("0016/target1", "0019/target1"),
    ),
    "linear2": (
        "Separate · 2 fitted calls, zero noise",
        "Fit deterministic two-call projections to clean Ay codes, starting from the same tuned models as the generative fits.",
        ("0016/target2", "0019/target2"),
    ),
    "direct": (
        "Direct · residual MSE",
        "Train two deterministic one-call translators from the base on aligned Ay codes. Neither uses teacher-generated labels.",
        ("0056", "0058"),
    ),
    "spectral": (
        "Direct · MSE + Fourier amplitude",
        "Add an 8 × 8 Fourier amplitude loss to the direct objectives. Both translators take one deterministic call.",
        ("0057", "0059"),
    ),
    "half": (
        "Direct · partial covariance match",
        "Adjust the direct outputs with a linear map halfway between a least-squares fit and a fit that matches the covariance of the training residuals.",
        ("0056/covariance_half", "0058/covariance_half"),
    ),
    "matched": (
        "Direct · full covariance match",
        "Adjust the direct outputs with a linear map fitted to reproduce the training residuals’ channel covariance.",
        ("0056/covariance_matched", "0058/covariance_matched"),
    ),
    "rfzero": (
        "Long reference · RF at zero noise",
        "Use the same RF translator weights as the reference and set the input noise to zero.",
        ("0020/temperature_0", "0022/temperature_0"),
    ),
    "rf065": (
        "Long reference · RF at T=.65",
        "Set the input noise to 65% of its reference scale on each RF translator. The upscalers are unchanged.",
        ("0020/temperature_0.65", "0022/temperature_0.65"),
    ),
    "rf085": (
        "Long reference · RF at T=.85",
        "Set the input noise to 85% of its reference scale on each RF translator. The upscalers are unchanged.",
        ("0020/temperature_0.85", "0022/temperature_0.85"),
    ),
    "long": (
        "Long reference · 30 min RF",
        "Tune each translator for 30 minutes and spend 30 minutes per source distilling it to one call.",
        BASELINE[3:],
    ),
}
TASK_NAMES = {
    "0000": "Base",
    "0009": "Full RF",
    "0013": "Medium",
    "0015": "Tiny",
    "0016": "Qwen",
    "0019": "FLUX.2",
    "0020": "Qwen",
    "0022": "FLUX.2",
    "0028": "Upscalers",
    "0029": "Upscalers",
    "0033": "Upscalers",
    "0044": "Both translators",
    "0052": "Upscalers",
    "0053": "Upscalers",
    "0056": "Qwen",
    "0057": "Qwen",
    "0058": "FLUX.2",
    "0059": "FLUX.2",
}


def available(selection: tuple[str, ...]) -> bool:
    """Only show options for which both source benchmarks have finished."""
    for specification, source in zip(selection, ("qwen", "flux"), strict=True):
        try:
            load_score(specification, source)
        except FileNotFoundError:
            return False
    return True


def lanes(result: dict, selection: tuple[str, ...]) -> dict[str, list]:
    """Build the ideal timeline from the charged ancestors and calibrated heads."""
    stages = result["stages"]
    plan = {}

    def add(lane: str, title: str, run: str, start: float, end: float) -> None:
        plan.setdefault(lane, []).append(
            dict(title=title, run=run, begin=start, length=end - start)
        )

    def ending(stage: Stage) -> float:
        return stage.seconds / 60 + max(
            [ending(parent) for parent in dependencies(stage.run)], default=0
        )

    for run, weights in stages.items():
        stage = Stage(run, weights)
        end = ending(stage)
        start = end - stage.seconds / 60
        lane = TASK_NAMES[run]
        if run in ("0028", "0029"):
            split = start + Stage(run, "minute_05").seconds / 60
            add(lane, "RF", run, start, split)
            if weights != "minute_05":
                add(lane, "Both students", run, split, end)
        elif run in ("0052", "0053"):
            split = min(end, start + Stage(run, "minute_25").seconds / 60)
            add(lane, "Both students", run, start, split)
            if end > split:
                add(lane, "DMD", run, split, end)
        else:
            title = (
                "RF"
                if run in ("0020", "0022")
                else "Direct"
                if training(run).get("schedule") == "direct"
                else "Fine-tune"
                if run in ("0016", "0019", "0044")
                else "All widths"
                if run == "0033"
                else "Pretrain"
                if run == "0000"
                else "Distill"
            )
            add(lane, title, run, start, end)
    for spec, task in zip(selection, ("qwen", "flux"), strict=True):
        stage, _, fit = load_score(spec, task)
        if fit:
            start = ending(stage)
            lane = (
                TASK_NAMES[stage.run]
                if stage.run != "0044"
                else ("Qwen fit" if task == "qwen" else "FLUX.2 fit")
            )
            add(lane, "Fit", stage.run, start, start + fit["total_seconds"] / 60)
    ordered = (
        "Base",
        "Full RF",
        "Upscalers",
        "Medium",
        "Tiny",
        "Qwen",
        "FLUX.2",
        "Both translators",
        "Qwen fit",
        "FLUX.2 fit",
    )
    segments = [block for row in plan.values() for block in row]
    if abs(sum(row["length"] for row in segments) - result["gpu_minutes_with_calibration"]) > 1e-6:
        raise ValueError("Timeline and GPU cost disagree")
    elapsed = max(row["begin"] + row["length"] for row in segments)
    if abs(elapsed - result["ideal_minutes_including_calibration"]) > 1e-6:
        raise ValueError("Timeline and critical path disagree")
    for start in {row["begin"] for row in segments}:
        used = sum(row["begin"] <= start + 1e-6 < row["begin"] + row["length"] for row in segments)
        if used > 4:
            raise ValueError("Ideal schedule needs more than four GPUs")
    return {
        name: sorted(plan[name], key=lambda item: item["begin"]) for name in ordered if name in plan
    }


def build() -> dict:
    translators = {name: row for name, row in TRANSLATORS.items() if available(row[2])}
    candidates = {
        f"{first}/{second}": family[2] + pair[2]
        for first, family in FAMILIES.items()
        for second, pair in translators.items()
    }
    results = compare({"baseline": BASELINE, **candidates})
    controls = results.pop("baseline")
    rows = {}
    for key, record in results.items():
        pair = translators[key.split("/")[1]]
        rows[key] = dict(
            gpu=record["gpu_minutes_with_calibration"],
            elapsed=record["ideal_minutes_including_calibration"],
            saved=record["saved_percent"],
            calls=[record["teacher_evaluations_min"], record["teacher_evaluations_max"]],
            calibration=record["calibration_minutes"],
            probes=record["calibration_evaluations"],
            lanes=lanes(record, pair[2]),
            scores={
                name: {k: v for k, v in score.items() if k not in ("change", "training_origin")}
                for name, score in record["outputs"].items()
            },
        )
    baseline = rows["long/long"]
    if baseline["gpu"] != controls["training_gpu_minutes"] or baseline["saved"] != 0:
        raise ValueError("Long reference differs from calculator")
    return dict(
        families={name: row[:2] for name, row in FAMILIES.items()},
        translators={name: row[:2] for name, row in translators.items()},
        rows=rows,
    )


def main() -> None:
    data = build()
    template = Path(__file__).with_suffix(".html").read_text()
    if template.count("__RECIPES__") != 1:
        raise ValueError("Expected one data marker")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(template.replace("__RECIPES__", payload))
    print(OUTPUT, len(data["rows"]), "combinations", OUTPUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
