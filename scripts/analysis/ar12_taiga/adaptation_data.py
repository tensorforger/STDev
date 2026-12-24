"""Export the screened AR12 data split for the source-independent adaptation command."""

import argparse
import json
import sys
from pathlib import Path

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

sys.path[:0] = [
    str(RESEARCH_DIRECTORY / "ar12_taiga"),
    str(REPOSITORY_ROOT / "scripts/pipelines/taiga"),
]
from adapt import recipe
from cropmix_v1 import buckets as fixed_crops
from interface import Plan
from latent_v1 import target_path
from multiscale_v1 import DEFAULT_MIX, groups

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "adaptation"


def manifest(plan: Plan, *, include_ay: bool) -> dict:
    """Transfer the screened training rows, probabilities and per-shard crop policy."""
    fixed = plan.trainer in {"cropmix_v1", "ranking_v1"} or plan.options.get("fixed_crops")
    areas = fixed_crops(plan)[0] if fixed else groups(plan)
    shards = []
    for size, items in areas.items():
        for item in items:
            shard = dict(
                source=item.source,
                rgb=str(item.pixels.relative_to(TRAINING_DATA_DIRECTORY)),
                native=str(item.latents.relative_to(TRAINING_DATA_DIRECTORY)),
                rows=item.rows,
                crop=[size.crop_height, size.crop_width],
                batch=size.batch,
            )
            if include_ay:
                labels = target_path(item.latents)
                ay = json.loads(labels.with_suffix(".json").read_text())
                native = json.loads(item.latents.with_suffix(".json").read_text())
                if ay["sha256"] != native["sha256"] or "teacher_sha256" not in ay:
                    raise ValueError(labels)
                shard["ay"] = str(labels.relative_to(TRAINING_DATA_DIRECTORY))
            shards.append(shard)
    return dict(mix=plan.options.get("mix", DEFAULT_MIX), shards=shards)


def export(source: str, trial: Plan | None = None) -> Path:
    """Save an AR12 plan or the original full mixture with 512² base crops."""
    plan = trial or Plan(9999, source, "dataset conversion", crop=512, batch=4)
    if source != plan.source:
        raise ValueError("The requested encoder must match the trial")
    content = manifest(plan, include_ay=trial is None or plan.trainer == "latent_v1")
    shards = content["shards"]
    OUTPUT.mkdir(exist_ok=True, parents=True)
    path = OUTPUT / (f"{source}.json" if trial is None else f"{plan.name}.json")
    path.write_text(json.dumps(content, separators=(",", ":")) + "\n")
    print(source, len(shards), sum(len(item["rows"]) for item in shards), path, flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, nargs="+")
    args = parser.parse_args()
    if args.runs:
        for number in args.runs:
            trial = recipe(number)
            export(trial.source, trial)
    else:
        for family in ("h3", "flux"):
            export(family)
