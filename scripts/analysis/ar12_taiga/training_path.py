"""Print the ordered AR12 training stages for one or more requested decoders."""

import argparse
import json
import shlex
import sys
from dataclasses import asdict
from functools import cache
from typing import TYPE_CHECKING

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)
from stdev.vaes.taiga import EFFORTS, SOURCES, decoder_name

if TYPE_CHECKING:
    from interface import Plan

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
ANALYSIS = REPOSITORY_ROOT / "scripts" / "analysis" / PHASE.name
PIPELINE = REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"
sys.path.insert(0, str(ANALYSIS))


@cache
def trial(number: int) -> "Plan":
    """Look up the immutable plan without opening local training outputs."""
    path = PHASE / "runs" / f"run_{number:04d}.py"
    plan = load_run(path).plan
    if plan.number != number:
        raise ValueError(path)
    return plan


def inputs(plan: "Plan") -> list[tuple[str, int, str]]:
    """Resolve weight inputs, excluding the plan's experimental comparator."""
    parents = []
    if plan.initial is not None:
        parents.append(("weights", plan.initial, plan.checkpoint))
    if "teacher" in plan.options:
        parents.append(
            ("teacher", plan.options["teacher"], plan.options.get("teacher_weights", "model"))
        )
    if "donor_run" in plan.options:
        parents.append(("donor", plan.options["donor_run"], "model"))
    return parents


def dependencies(numbers: list[int]) -> list["Plan"]:
    """Topological order, keeping shared ancestors only once."""
    selected = {}

    def visit(number: int) -> None:
        if number in selected:
            return
        plan = trial(number)
        for role, parent, _ in inputs(plan):
            if parent >= number:
                raise ValueError(f"Invalid {role} on {plan.name}")
            source = plan.options["donor"] if role == "donor" else plan.source
            if trial(parent).source != source:
                raise ValueError(f"Incorrect source of {role} on {plan.name}")
            visit(parent)
        selected[number] = plan

    for number in numbers:
        visit(number)
    return list(selected.values())


def preparation(plan: "Plan") -> list[str]:
    """List fits that depend on the chosen path in addition to the shared data and weights."""
    commands = []

    def add(tool: str, *args: object, pipeline: bool = False) -> None:
        path = (PIPELINE if pipeline else ANALYSIS) / (tool + ".py")
        if not path.is_file():
            raise FileNotFoundError(path)
        tokens = ["python", "-I", str(path.relative_to(REPOSITORY_ROOT))]
        commands.append(shlex.join(tokens + [str(value) for value in args]))

    options = plan.options
    if "fit_inputs" in options:
        add("refit_inputs", plan.number)
    if "collapse" in options:
        scale = 8 if plan.architecture == "packed_v1" else 4
        add("fit_preview", plan.initial, "--count", options["collapse"], "--scale", scale)
    if "refit" in options:
        skip = ["--skip"] if plan.network.get("skip_trunk") else []
        add(
            "fit_compact",
            plan.initial,
            "--count",
            options["refit"],
            "--depth",
            plan.network["depth"],
            *skip,
        )
    if stage := options.get("narrow_stage"):
        if options["calibration"] != 512:
            raise ValueError(plan.name)
        add("fit_channels", plan.initial, stage, plan.network[stage])
    if "calibration" in options and plan.initial is None:
        if options.get("pretrained") == "flux_transfer":
            add("fit_context", "--count", options["calibration"])
        elif plan.architecture in ("field_v1", "swift_v1"):
            add("fit_alignment", "--count", options["calibration"])
        else:
            raise ValueError(f"Unknown calibration in {plan.name}")
    if "donor" in options:
        pool = (TRAINING_DATA_DIRECTORY / "taiga_4klsdb_20k").relative_to(REPOSITORY_ROOT)
        donor = options["donor"]
        args = [
            "--native",
            pool / f"{plan.source}_000.npy",
            "--donor-means",
            pool / f"{donor}_000.npy",
            "--name",
            plan.source,
        ]
        if "donor_run" in options:
            parent = trial(options["donor_run"])
            folder = ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name / "packages" / parent.name
            path = (folder / decoder_name(donor, parent.effort)).relative_to(REPOSITORY_ROOT)
            add("export", parent.number, "--trial", pipeline=True)
            args.extend(["--device", "cpu", "--threads", 12 if plan.effort == "high" else 6])
            if plan.network.get("frame_affine"):
                args.append("--frame-affine")
            if plan.architecture == "direct_v1":
                args.extend(["--stem-kernel", plan.network["kernel"]])
                if options.get("match_features"):
                    args.append("--match-features")
            add("transfer", *args, "--package", path, pipeline=True)
        else:
            add(
                "initialize_high",
                *args,
                "--ay",
                pool / "ay_000.npy",
                "--donor",
                donor,
                pipeline=True,
            )
    return commands


def selection(source: str | None, effort: str | None) -> dict[str, str]:
    """Read frozen selections by key. A run may have several scoring variants."""
    selected = json.loads((PHASE / "status.json").read_bytes()).get("selections")
    if not selected:
        raise ValueError("Selections are still open. Request individual experiments with --runs")
    return {
        f"{family} {level}": selected[family][level]
        for family in ([source] if source else SOURCES)
        for level in ([effort] if effort else EFFORTS)
    }


def describe(plan: "Plan") -> str:
    """Describe the first weight source for a new path."""
    parents = inputs(plan)
    if parents:
        return " + ".join(f"{role} {number:04d} {key}" for role, number, key in parents)
    if plan.architecture in ("transport_v4", "transport_v10"):
        return f"Steppe {plan.options['donor']} base"
    if plan.architecture == "transport_v2":
        name = plan.options.get("pretrained", "base")
        return f"Steppe {plan.source} base" if name == "base" else "FLUX.2 quality"
    if plan.architecture == "bridge_v1":
        return f"Steppe {plan.source} one-step"
    if plan.architecture == "field_v1":
        return "Ay WiT + fitted inputs"
    if plan.options.get("transfer"):
        return "Ay Preview + fitted inputs" if plan.effort == "low" else "Ay WiT + Steppe alignment"
    return "fresh weights"


def chosen_stages(targets: dict[str, str]) -> tuple[list[str], list[str]]:
    """Separate training budgets, final-stage settings and deployment-only sampler overrides."""
    if not any("/" in key for key in targets.values()):
        return [], []
    from multiscale_v1 import DEFAULT_MIX
    from replay_selection import export_arguments

    results = {r["key"]: r for r in json.loads((PHASE / "results.json").read_bytes())}
    final = [
        "",
        "## Selected weights",
        "",
        "Minutes include every training ancestor once for each package. The stages common to several packages count once in the combined total below. The sampling column shows inference settings. The last RGB stage can use a different number of calls.",
        "",
        "| Package | Run | Checkpoint | Minutes | Parameters | Sampling | Noise |",
        "|---|---|---|---:|---:|---|---:|",
    ]
    schedule = [
        "",
        "## Last RGB stage",
        "",
        "Batch and crop refer to the 1024² photo stream. Other streams can use different shapes. The margin adds surrounding context outside the RGB loss. The photo column gives the probability of drawing the base stream on an update. Groups count DINOv2 channels per covariance block. The phase column is the coefficient inside the perceptual term. The token column is the ratio of the DINOv2 adversarial weight to the VGG adversarial weight.",
        "",
        "| Run | Seed | Warmup updates | Batch × crop | Margin | Base photos | Pixel L1 | Phase | Groups | Token |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    export = [
        "",
        "## Export the chosen variants",
        "",
        "Use a fresh exports directory with no existing deployment files. These commands apply the selected checkpoint and sampling overrides. The export check uses the additional 4KLSDB tail from the preparation instructions. A newly trained package will have a different digest.",
        "",
        "```bash",
    ]
    for package, key in targets.items():
        source, effort = package.split()
        score = results[key]
        plan = trial(int(score["name"].removeprefix("run_")))
        command = export_arguments(score, effort)
        if source != plan.source or source != score["source"] or effort not in EFFORTS:
            raise ValueError(key)
        checkpoint = command[command.index("--checkpoint") + 1]
        minutes = sum(r.seconds for r in dependencies([plan.number])) / 60
        label = ("H3" if source == "h3" else "FLUX.2") + " " + effort.title()
        final.append(
            f"| {label} | {plan.number:04d} | {checkpoint} | {minutes:g} | {score['parameters'] / 1e6:.2f} M | {score['sampler']} | {score.get('noise') or 0:g} |"
        )
        o = plan.options
        photos = o.get("mix", DEFAULT_MIX).get("photos", 0)
        group = str(o.get("group_width", 64)) if o.get("distribution", 0) else "—"
        schedule.append(
            f"| {plan.number:04d} | {plan.seed} | {plan.warmup} | {plan.batch} × {plan.crop}² | {o.get('margin', 0)} | {photos:.1%} | {o.get('pixel', 1):g} | {o.get('phase', 0):g} | {group} | {o.get('token_ratio', 0):g} |"
        )
        export.append(shlex.join(["python", "-I", *command]))
    export.append("```")
    return [*final, *schedule, "", "## Training stages"], export


def render(plans: list["Plan"], targets: dict[str, str]) -> str:
    """Print a readable recipe with the exact ordered commands for a fresh checkout."""
    total = sum(p.seconds for p in plans) / 60
    lines = ["# Taiga training path", ""]
    for name, target in targets.items():
        p = trial(int(target.partition("/")[0].removeprefix("run_")))
        flag = " · ".join([p.source, p.effort, p.label]) if target == p.name else name
        lines.append(f"* {flag} · `{target}`")
    settings, exports = chosen_stages(targets)
    lines.extend(settings)
    lines.extend(
        [
            "",
            f"{len(plans)} distinct training stages · {total:g} scheduled GPU minutes.",
            "Each stage runs to the end even when the selected weights come from an earlier snapshot.",
            "The budget excludes external pretraining, data preparation, preflights, fits and evaluation.",
            "",
            "| Run | Source | Configuration | Initialization | Trainer | Minutes | Peak LR | Base crop |",
            "|---|---|---|---|---|---:|---:|---:|",
        ]
    )
    for p in plans:
        lines.append(
            f"| {p.number:04d} | {p.source} | {p.label} | {describe(p)} | {p.trainer} | {p.seconds / 60:g} | {p.rate:g} | {p.batch} × {p.crop}² |"
        )
    lines.extend(
        [
            "",
            "Start from a fresh checkout with the AR12 environment, weights,",
            "screened native training caches, multiscale mix and Axis cache prepared.",
            "Follow `research/ar12_taiga/instruction.md` for these shared prerequisites.",
        ]
    )
    if any(p.trainer == "latent_v1" or p.architecture == "transport_v10" for p in plans):
        lines.append("Include the frozen Ay targets from `scripts/data/taiga_targets.py`.")
    if any(p.options.get("pretrained") in ("quality", "flux_transfer") for p in plans):
        lines.append("Restore the internal `ayvae_flux_v1_quality` checkpoint.")
    if any("donor" in p.options for p in plans):
        lines.append(
            "Donor transfer uses the screened first shard and pinned file digests. A retrained donor needs a fresh transfer and its own plan with the new digests."
        )
    lines.extend(
        [
            "",
            "Run from the repository root after activating the environment.",
            "Durations are wall clocks. Update counts and retrained weights can vary.",
            "Each phase command includes evaluation. Check the preflight before starting its full job.",
            "",
            "```bash",
        ]
    )
    seen = set()
    for plan in plans:
        for command in preparation(plan):
            if command not in seen:
                lines.append(command)
                seen.add(command)
        stage = f"research/infra/start_round.sh {PHASE.name} {plan.number:04d}"
        lines.extend((stage + " --smoke", "TRAINING_TIME_LIMIT=7h " + stage))
    return "\n".join([*lines, "```", *exports, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=int, nargs="+", help="Specific trial IDs in place of frozen selections"
    )
    parser.add_argument("--source", choices=tuple(SOURCES))
    parser.add_argument("--effort", choices=EFFORTS)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Include all plan fields and commands for further analysis",
    )
    args = parser.parse_args()
    if args.runs:
        if args.source or args.effort:
            parser.error("Choose either --runs or filters on frozen selections")
        numbers = args.runs
        targets = {f"{trial(n).source} {trial(n).effort} · {n:04d}": trial(n).name for n in numbers}
    else:
        targets = selection(args.source, args.effort)
        numbers = [int(key.partition("/")[0].removeprefix("run_")) for key in targets.values()]
    plans = dependencies(numbers)
    if args.json:
        print(
            json.dumps(
                dict(
                    targets=targets,
                    steps=[
                        dict(plan=asdict(p), inputs=inputs(p), prepare=preparation(p))
                        for p in plans
                    ],
                ),
                indent=2,
            )
        )
    else:
        print(render(plans, targets))


if __name__ == "__main__":
    main()
