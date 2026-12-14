"""Evaluate paired differences using held-out foregrounds and whole photos as resampling units."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
sys.path.insert(0, str(RESEARCH_DIRECTORY.parent / "scripts" / "analysis" / "ar09_vae"))
from patch_effect import digest, distance, omitted
from transparent import COUNT, DIGEST, FEATURES, TEST, TRUSTED

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "paired"
SEED = 2609
FOLDS = 16
REPLICATES = 4096
REFERENCES = ("ming", "oracle", "0133", "conversion")


def folder(name: str, matched: bool = False) -> Path:
    if name in REFERENCES:
        assert not matched
        return BENCHMARK_OUTPUTS_DIRECTORY / "ar10_rgba" / ("reference_" + name)
    assert re.fullmatch(r"[0-9]{4}", name)
    return (
        RESEARCH_OUTPUTS_DIRECTORY
        / "ar10_rgba"
        / ("run_" + name)
        / ("benchmark_matched/paired" if matched else "benchmark")
    )


def foregrounds() -> np.ndarray:
    manifest = json.loads((TEST / "manifest.json").read_text())
    assert manifest["sha256"] == DIGEST
    return np.array([source["kind"] for source in manifest["assets"]])


def read(path: Path) -> dict:
    record = json.loads((path / "metrics.json").read_text())
    assert record["settings"]["transparent"] == DIGEST
    return record


def groups(labels: np.ndarray) -> np.ndarray:
    """Assign both views and all four backgrounds of a foreground to the same fold."""
    rng = np.random.default_rng(SEED)
    parts = [rng.permutation(np.flatnonzero(labels == key)).reshape(FOLDS, -1) for key in TRUSTED]
    indices = np.concatenate(parts, axis=1)
    assert np.array_equal(np.sort(indices.ravel()), np.arange(COUNT))
    return indices


def jackknife(name: str, source: torch.Tensor, splits: np.ndarray) -> dict:
    """Compute full and leave-group-out FIDs for [1024,8,2048] reference patch features."""
    dataset = folder(name)
    prediction = dataset / "render_features.npy"
    path = OUT / (name + "-sensitivity.json")
    metadata = dict(
        weights=read(dataset)["settings"]["weights"],
        source=digest(FEATURES),
        predicted=digest(prediction),
        groups=splits.tolist(),
        seed=SEED,
    )
    if path.exists():
        previous = json.loads(path.read_text())
        if previous["meta"] == metadata:
            return previous
    generated = torch.from_numpy(np.load(prediction, mmap_mode="c")).reshape(COUNT, 8, -1)
    assert source.shape == generated.shape == (COUNT, 8, 2048)
    start = time.monotonic()
    estimates = []
    for real, fake in zip(
        omitted(source, splits, False), omitted(generated, splits, False), strict=True
    ):
        estimates.append(distance(real, fake))
        if len(estimates) == 1:
            official = read(dataset)["rgba"]["metrics"]["native"]["composite_patch_fid"]
            assert abs(estimates[0] - official) < 1e-5, (estimates[0], official)
    result = dict(
        meta=metadata, full=estimates[0], omitted=estimates[1:], seconds=time.monotonic() - start
    )
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def compare_fid(baseline: dict, candidate: dict) -> dict:
    assert baseline["meta"]["source"] == candidate["meta"]["source"]
    assert baseline["meta"]["groups"] == candidate["meta"]["groups"]
    changes = np.array(candidate["omitted"]) - np.array(baseline["omitted"])
    return dict(
        delta=candidate["full"] - baseline["full"],
        se=float(changes.std() * np.sqrt(len(changes) - 1)),
        minimum=float(changes.min()),
        maximum=float(changes.max()),
        lower=int((changes < 0).sum()),
        groups=len(changes),
    )


def collect(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """One equally weighted value per subject. Missing means neither crop contains a region."""
    values = {}
    with np.load(path / "per_foreground.npz", allow_pickle=False) as data:
        indices = data["indices"]
        for key in data.files:
            if key == "indices":
                continue
            entries = data[key].astype(np.float64)
            count = np.isfinite(entries).sum(1)
            mean = np.full(len(indices), np.nan)
            seen = np.flatnonzero(count)
            mean[seen] = np.nansum(entries[seen], axis=1) / count[seen]
            values[key] = mean
    return indices, values


def bootstrap(
    first: dict[str, np.ndarray], second: dict[str, np.ndarray], strata: np.ndarray
) -> dict:
    """Percentile intervals for subject-level differences at fixed stratum sizes."""
    keys = list(first)
    differences = np.stack([np.asarray(second[key]) - first[key] for key in keys], axis=1)
    assert len(strata) == len(differences)
    valid = np.isfinite(differences)
    meaningful = valid.any(axis=0)
    differences = np.nan_to_num(differences[:, meaningful])
    valid = valid[:, meaningful].astype(np.float64)
    keys = [key for key, ok in zip(keys, meaningful, strict=True) if ok]
    length = valid.sum(0)
    means = differences.sum(0) / length
    rng = np.random.default_rng(SEED)
    total = np.zeros((REPLICATES, len(keys)))
    denominator = np.zeros_like(total)
    for stratum in np.unique(strata):
        ids = np.flatnonzero(strata == stratum)
        weights = rng.multinomial(
            len(ids), np.full(len(ids), 1 / len(ids)), size=REPLICATES
        ).astype(np.float64)
        total += weights @ differences[ids]
        denominator += weights @ valid[ids]
    samples = np.divide(total, denominator, where=denominator > 0, out=np.full_like(total, np.nan))
    low, high = np.nanquantile(samples, [0.025, 0.975], axis=0)
    se = np.nanstd(samples, axis=0, ddof=1)
    return {
        key: dict(
            n=int(length[i]),
            delta=float(means[i]),
            se=float(se[i]),
            low=float(low[i]),
            high=float(high[i]),
        )
        for i, key in enumerate(keys)
    }


def paired(baseline: str, candidate: str, labels: np.ndarray, matched: bool) -> dict:
    first = folder(baseline, matched)
    second = folder(candidate, matched)
    indices, a = collect(first)
    other, b = collect(second)
    assert np.array_equal(indices, other)
    selected = labels[indices]
    groups = {key: selected == key for key in np.unique(selected) if key != "bubbles"}
    groups["aim"] = np.char.startswith(selected, "aim_")
    groups["native"] = indices < COUNT
    result = {}
    for key, mask in groups.items():
        if mask.any():
            result[key] = bootstrap(
                {k: v[mask] for k, v in a.items()},
                {k: v[mask] for k, v in b.items()},
                selected[mask],
            )
    if not matched:
        x, y = [json.loads((path / "per_image.json").read_text()) for path in (first, second)]
        assert x.pop("sample_names") == y.pop("sample_names") == [f"{i:04d}" for i in range(1000)]
        result["axis"] = bootstrap(x, y, np.zeros(1000))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidates", nargs="+")
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--fid", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    labels = foregrounds()
    if args.fid:
        assert not args.matched
        reference = torch.load(FEATURES, weights_only=True, map_location="cpu")
        assert reference["sha256"] == DIGEST
        features = reference["features"].reshape(COUNT, 8, -1)
        splits = groups(labels)
        base = jackknife(args.baseline, features, splits)
    for name in args.candidates:
        record = dict(
            baseline=read(folder(args.baseline, args.matched))["settings"],
            candidate=read(folder(name, args.matched))["settings"],
            seed=SEED,
            replicates=REPLICATES,
            paired=paired(args.baseline, name, labels, args.matched),
        )
        if args.fid:
            generated = jackknife(name, features, splits)
            record["fid"] = compare_fid(base, generated)
            print(name, "minus", args.baseline, "FID", record["fid"], flush=True)
        suffix = "-matched" if args.matched else "-fid" if args.fid else ""
        file = OUT / f"{name}-minus-{args.baseline}{suffix}.json"
        file.write_text(json.dumps(record, indent=2, allow_nan=False))
        for group, metrics in [
            (
                "native",
                (
                    "composite_lpips",
                    "composite_psnr",
                    "alpha_mae",
                    "edge_mae",
                    "fringe_mae",
                    "interior_mae",
                ),
            ),
            ("aim_transparent", ("alpha_mae", "edge_mae")),
            ("axis", ("psnr", "ciede2000", "alpha_mae")),
        ]:
            if group not in record["paired"]:
                continue
            values = record["paired"][group]
            print(
                name,
                "minus",
                args.baseline,
                group,
                "delta (SE)",
                *[f"{key} {values[key]['delta']:.6g} ({values[key]['se']:.3g})" for key in metrics],
                flush=True,
            )


if __name__ == "__main__":
    main()
