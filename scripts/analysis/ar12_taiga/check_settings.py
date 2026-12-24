"""Compare portable training settings and manifests with AR12 plans without training on Axis."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from stdev.paths import DEV_DIRECTORY, REPOSITORY_ROOT, RESEARCH_DIRECTORY
from stdev.pipelines.taiga.direct import SPACES

sys.path[:0] = [
    str(REPOSITORY_ROOT / "scripts/analysis/ar12_taiga"),
    str(REPOSITORY_ROOT / "scripts/pipelines/taiga"),
]
from adapt import FORMAT, Adaptation, bounded, buckets, make_plan, parse_args, recipe
from adaptation_data import fixed_crops, manifest, target_path
from interface import Plan
from multiscale_v1 import DEFAULT_MIX, groups, weights


def expected_data(plan: Plan) -> tuple[dict, dict]:
    """Form the original trainer's ordered geometry and shard groups."""
    if plan.trainer in {"cropmix_v1", "ranking_v1"} or plan.options.get("fixed_crops"):
        return fixed_crops(plan)
    areas = defaultdict(list)
    for size, items in groups(plan).items():
        geometry = bounded(
            size, plan.options["maximum_pixels"], plan.options.get("crop_alignment", 64)
        )
        if plan.trainer == "latent_v1":
            items = [replace(item, pixels=target_path(item.latents)) for item in items]
        areas[geometry].extend(items)
    return areas, weights(areas, plan.options.get("mix", DEFAULT_MIX))


def check_trial(plan: Plan, root: Path, check_data: bool) -> Adaptation:
    """Check settings with valid placeholder metadata and never load placeholder weights."""
    path = root / "fixture.safetensors"
    network = plan.network.copy()
    if "noise" not in network and "calls" not in network:
        network["kind"] = "preview" if plan.effort == "low" else "window"
    if "calls" in network:
        network.update(calls=1, shift=1.0, correction=0.0)
    template = dict(space=asdict(SPACES[plan.source]), effort=plan.effort, network=network, fit={})
    save_file(
        {"marker": torch.tensor([0.0])},
        path,
        metadata={"format": FORMAT, "description": json.dumps(template)},
    )
    velocity = plan.trainer == "latent_v1"
    dataset = root / "manifest.json"
    dataset.write_text(json.dumps(manifest(plan, include_ay=velocity) if check_data else {}))
    command = [
        "--initial",
        str(path),
        "--manifest",
        str(dataset),
        "--name",
        "fixture",
        "--recipe-run",
        f"{plan.number:04d}",
    ]
    new = make_plan(parse_args(command))
    for field in ("rate", "warmup", "seconds", "seed"):
        assert getattr(plan, field) == getattr(new, field), (field, plan.number)
    assert new.options["recipe_run"] == plan.number
    assert new.effort == plan.effort
    if "calls" in network and network["readout"] == "high" and not velocity:
        other = "medium" if plan.effort == "high" else "high"
        renamed = make_plan(parse_args([*command, "--effort", other]))
        assert renamed.effort == other and renamed.network == new.network
        assert renamed.options == new.options
    assert new.options.get("velocity", False) == velocity
    if not velocity:
        assert (new.gram, new.perceptual) == (plan.gram, plan.perceptual)
        expected = dict(
            pixel=1.0,
            phase=0.0,
            image_phase=False,
            train_alignment=False,
            margin=0,
            token_ratio=0.0,
            ranking=0.0,
            distribution=0.0,
            moment_decay=0.97,
            group_width=64,
            critic_start=0.05,
            ramp=0.10,
            jitter=16,
            critic_rate=2.5e-5,
            adversarial=0.01,
        )
        for name, default in expected.items():
            assert new.options.get(name, default) == plan.options.get(name, default), (
                name,
                plan.number,
            )
        if "calls" in plan.network:
            assert new.options["gradient_calls"] == plan.options.get("gradient_calls", 1)
            for key in ("calls", "shift", "correction"):
                assert new.network[key] == plan.network[key]
        override = make_plan(
            parse_args(["--pixel", "0.82", "--rate", "0.00005", *command, "--seed", "421"])
        )
        assert (override.rate, override.seed, override.options["pixel"]) == (0.00005, 421, 0.82)
    for key, default in [("maximum_pixels", None), ("hold", 0.5), ("crop_alignment", 64)]:
        assert new.options[key] == plan.options.get(key, default), (key, plan.number)
    if check_data:
        original, chances = expected_data(plan)
        actual, measured = buckets(new)
        assert list(original) == list(actual), (list(original), list(actual))
        for size in original:
            assert original[size] == actual[size], (plan.number, size)
            assert chances[size] == measured[size], (plan.number, size)
    return new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="*")
    parser.add_argument("--data", action="store_true")
    args = parser.parse_args()
    paths = sorted((RESEARCH_DIRECTORY / "ar12_taiga/runs").glob("run_????.py"))
    numbers = args.numbers or [int(item.stem[-4:]) for item in paths]
    required = {56, 59, 67, 86, 87, 94, 100, 106, 115, 116, 144, 146}
    results = Counter()
    with TemporaryDirectory(dir=DEV_DIRECTORY) as folder:
        for number in numbers:
            try:
                plan = recipe(number)
            except ValueError:
                if args.numbers or number in required:
                    raise
                continue
            try:
                check_trial(plan, Path(folder), args.data)
            except Exception as error:
                raise ValueError(f"Failed schedule {plan.name}") from error
            required.discard(number)
            results[plan.trainer] += 1
        if not args.numbers:
            assert not required, required
    print(
        sum(results.values()), "plans", dict(results), "with data" if args.data else "settings only"
    )


if __name__ == "__main__":
    main()
