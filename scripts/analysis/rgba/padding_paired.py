"""Separate variation over held-out photos and sampling draws from training-seed dependence."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
from paired import compare_fid, digest, distance, omitted

DATASET = "ar09_imagenette_128"
FEATURES = BENCHMARK_CACHE_DIRECTORY / DATASET / "features.pt"
DATA = BENCHMARK_DATA_DIRECTORY / DATASET
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba"
RGB = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba" / "learnability" / "photo"
GROUPS = 25
SEED = 548031
PROFILES = {
    "rgb": "default",
    "mask": "default",
    "preserve": "default",
    "inert": "clamped",
    "input": "analytic",
    "light": "default",
    "medium": "default",
    "full": "default",
    "analytic": "analytic",
    "clamped": "clamped",
}


def split(labels: torch.Tensor) -> np.ndarray:
    """Assign [3925] ordered held-out class labels to 25 groups of 157, preserving their proportions."""
    rng = np.random.default_rng(SEED)
    parts = [rng.permutation(np.flatnonzero(labels.numpy() == c)) for c in labels.unique().tolist()]
    values = np.concatenate(parts).reshape(-1, GROUPS).T
    assert values.shape == (GROUPS, 157)
    np.testing.assert_array_equal(np.sort(values.ravel()), np.arange(len(labels)))
    return values


def locate(
    policy: str, width: int, seed: int, steps: int, extended: bool
) -> tuple[Path, dict, dict, dict]:
    model = "full" if policy in ("analytic", "clamped") else policy
    key = "matched"
    if extended:
        assert model in ("full", "rgb")
        folder = OUT / "dit_padding" / str(seed) / f"w{width}-{model}-1-2-4"
        key = str(steps)
    elif policy == "rgb":
        folder = RGB / str(seed) / "full"
    elif policy in ("mask", "preserve"):
        folder = OUT / "padded_training" / str(seed) / ("padded16-" + policy)
    else:
        folder = OUT / "dit_padding" / str(seed) / f"w384-{model}-1"
        key = str(steps)
    record = json.loads((folder / "metrics.json").read_text())
    point = record["training"]["points"][key]
    assert point["steps"] == steps
    settings = record.get("settings", record)
    assert settings["task"] == "photo" and settings["seed"] == seed and settings["hff"] is None
    if extended and policy in ("analytic", "clamped"):
        folder = OUT / "padding_sampler" / str(seed) / f"w{width}-{steps}"
        saved = json.loads((folder / (policy + ".json")).read_text())
        assert saved["steps"] == steps and saved["draw"] == point["draw"]
        score = saved["result"]
        prefix = policy
    elif key != "matched":
        rule = PROFILES[policy]
        score = record["results"][key][rule]
        prefix = key + "-" + rule
    else:
        score = record["results"][key]
        prefix = "matched"
    assert score["sampling_seed"] == 810 and score["steps"] == 24 and score["samples"] == 3925
    return folder / (prefix + "_features.pt"), record, point, score


def estimate(policy: str, width: int, seed: int, steps: int, extended: bool) -> dict:
    file, record, point, scores = locate(policy, width, seed, steps, extended)
    meta = dict(
        source=digest(FEATURES),
        predicted=digest(file),
        seed=seed,
        groups=[GROUPS, SEED],
        trunk=record["training"]["trunk"],
        draw=point["draw"],
        steps=steps,
    )
    directory = (
        OUT / "padding_paired" / str(seed) / f"w{width}-{steps}" / ("long" if extended else "short")
    )
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / (policy + ".json")
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["meta"] == meta:
            return saved
    assert digest(DATA / "manifest.json") == record["data"]["test_sha256"]
    real = torch.load(FEATURES, map_location="cpu", weights_only=True, mmap=True)["real"]
    labels = torch.from_numpy(np.load(DATA / "labels.npy"))
    fake = torch.load(file, map_location="cpu", weights_only=True)
    ids = torch.randperm(len(labels), generator=torch.Generator().manual_seed(710))
    assert torch.equal(labels[ids], fake["labels"])
    generated = fake["features"][ids.argsort()]
    assert generated.shape == real.shape == (3925, 2048)
    groups = split(labels)
    values = [
        distance(a, b)
        for a, b in zip(
            omitted(real[:, None], groups, False),
            omitted(generated[:, None], groups, False),
            strict=True,
        )
    ]
    assert abs(values[0] - scores["fid"]) < 0.001, (policy, values[0], scores["fid"])
    result = dict(meta=meta, full=values[0], omitted=values[1:])
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", choices=PROFILES)
    parser.add_argument("candidates", nargs="*")
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--multiples", type=int, nargs="+", default=[1])
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    assert all(x in PROFILES for x in args.candidates)
    assert args.extended or (args.seed == 910 and args.width == 384 and args.multiples == [1])
    torch.set_num_threads(7)
    for multiple in args.multiples:
        steps = 15136 * multiple
        a = estimate(args.baseline, args.width, args.seed, steps, args.extended)
        for policy in args.candidates:
            b = estimate(policy, args.width, args.seed, steps, args.extended)
            for k in ("seed", "trunk", "draw", "steps"):
                assert a["meta"][k] == b["meta"][k]
            change = compare_fid(a, b)
            print(
                args.width,
                args.seed,
                steps,
                policy,
                "minus",
                args.baseline,
                *(round(change[k], 5) for k in ("delta", "se", "minimum", "maximum", "lower")),
                flush=True,
            )


if __name__ == "__main__":
    main()
