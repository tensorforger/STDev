"""Evaluate short DiT score differences under paired omissions of held-out layers and sampling draws."""

import argparse
import json
import re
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

DATA = BENCHMARK_CACHE_DIRECTORY / "rgba_generation_v1" / "holdout.pt"
TRIALS = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba" / "learnability" / "layers"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "paired_generation"
FOLDS = 16
RANDOM = 19720


def balanced(labels: torch.Tensor) -> np.ndarray:
    """Assign the [N] classes of one crop per held-out subject to 16 balanced groups."""
    rng = np.random.default_rng(RANDOM)
    groups = [
        rng.permutation(np.flatnonzero(labels.numpy() == key)).reshape(FOLDS, -1)
        for key in labels.unique().tolist()
    ]
    result = np.concatenate(groups, axis=1)
    np.testing.assert_array_equal(np.sort(result.flatten()), np.arange(len(labels)))
    return result


def arrange(
    real: dict, predicted: dict, alpha: bool
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Pair [N,K,2048] real features and generated draws using the known class permutation."""
    labels = real["labels"]
    n = len(labels)
    assert n == 2368 and torch.equal(labels[: n // 2], labels[n // 2 :])
    permutation = torch.randperm(n, generator=torch.Generator().manual_seed(710))
    assert torch.equal(labels[permutation], predicted["labels"])
    if alpha:
        actual = real["matte"][:, None]
        generated = predicted["matte"][permutation.argsort(), None]
    else:
        actual = real["render"]
        subset = permutation[predicted["labels"] != 4]
        generated = predicted["render"][subset.argsort()]
        labels = labels[labels != 4]
    assert actual.shape == generated.shape
    count = len(labels) // 2
    assert len(actual) == 2 * count and torch.equal(labels[:count], labels[count:])
    groups = balanced(labels[:count])
    views = np.concatenate((groups, groups + count), axis=1)
    return actual, generated, views


def kernel(x: torch.Tensor, y: torch.Tensor, groups: np.ndarray, same: bool) -> torch.Tensor:
    """Cubic kernel on two [N,K,2048] sets averaged over matching backgrounds for all omissions."""
    assert x.shape == y.shape
    weights = torch.ones((FOLDS + 1, len(x)), dtype=torch.float64)
    weights[1:].scatter_(1, torch.from_numpy(groups), 0)
    count = weights.sum(1)
    denominator = count * (count - int(same))
    total = 0.0
    for a, b in zip(x.unbind(1), y.unbind(1), strict=True):
        matrix = (a.double() @ b.double().T / 2048 + 1).pow_(3)
        if same:
            matrix.fill_diagonal_(0.0)
        total = total + ((weights @ matrix) * weights).sum(1) / denominator
    return total / x.shape[1]


def estimate(name: str, seed: int, key: str) -> dict:
    assert re.fullmatch(r"[a-z0-9_-]+", name)
    root = TRIALS / str(seed) / name
    data = json.loads((root / "metrics.json").read_text())
    points = data["training"]["points"]
    point = points[key]
    tag = next(k for k in points if points[k]["ema_file"] == point["ema_file"])
    source = root / (tag + "_features.pt")
    result = data["results"][key]
    assert not data["smoke"] and result["steps"] == 24 and result["sampling_seed"] == 810
    meta = dict(
        source=digest(DATA),
        predicted=digest(source),
        seed=seed,
        weights=data["weights"],
        trunk=data["training"]["trunk"],
        draw=point["draw"],
        steps=point["steps"],
        sample_seed=result["sampling_seed"],
        groups=[RANDOM, FOLDS],
    )
    path = OUT / str(seed) / f"{name}-{key}.json"
    if path.exists():
        record = json.loads(path.read_text())
        if record["meta"] == meta:
            return record
    path.parent.mkdir(exist_ok=True, parents=True)
    truth = torch.load(DATA, map_location="cpu", weights_only=True)
    fake = torch.load(source, map_location="cpu", weights_only=True)
    manifest = BENCHMARK_DATA_DIRECTORY / "rgba_generation_v1" / "manifest.json"
    assert digest(manifest) == data["data"]["test_sha256"]
    assert truth["sha256"] == json.loads(manifest.read_text())["sha256"]
    report = dict(meta=meta, estimates={})
    for alpha in (False, True):
        x, y, folds = arrange(truth, fake, alpha)
        fids = [
            distance(a, b)
            for a, b in zip(omitted(x, folds, False), omitted(y, folds, False), strict=True)
        ]
        kids = (
            kernel(x, x, folds, True) + kernel(y, y, folds, True) - 2 * kernel(x, y, folds, False)
        ).tolist()
        for metric, values in [("fid", fids), ("kid", kids)]:
            label = ("alpha_" if alpha else "") + metric
            delta = abs(values[0] - result[label])
            assert delta < (1e-5 if metric == "fid" else 2e-6), (label, values[0], result[label])
            report["estimates"][label] = dict(full=values[0], omitted=values[1:])
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def compare(first: str, second: str, a: dict, b: dict, seed: int, key: str) -> None:
    for label in ("source", "seed", "trunk", "draw", "steps", "sample_seed", "groups"):
        assert a["meta"][label] == b["meta"][label], label
    scores = {}
    for metric in a["estimates"]:
        left = dict(meta=a["meta"], **a["estimates"][metric])
        right = dict(meta=b["meta"], **b["estimates"][metric])
        value = compare_fid(left, right)
        scores[metric] = value
        print(
            second,
            "minus",
            first,
            metric,
            *(round(value[k], 6) for k in ("delta", "se", "minimum", "maximum", "lower")),
            flush=True,
        )
    destination = OUT / str(seed) / f"{second}-minus-{first}-{key}.json"
    destination.write_text(
        json.dumps(
            dict(baseline=a["meta"], candidate=b["meta"], changes=scores), indent=2, allow_nan=False
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidates", nargs="*")
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--key", choices=("matched", "matched_late"), default="matched")
    args = parser.parse_args()
    torch.set_num_threads(7)
    a = estimate(args.baseline, args.seed, args.key)
    for name in args.candidates:
        b = estimate(name, args.seed, args.key)
        compare(args.baseline, name, a, b, args.seed, args.key)


if __name__ == "__main__":
    main()
