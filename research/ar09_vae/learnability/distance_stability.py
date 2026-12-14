"""Check sensitivity of final Fréchet differences to paired subsets of generated draws."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CACHE, MINUTES, RESULTS, SAMPLES, VAE_NAMES, write_json
from metrics import FEATURES

FOLDS = 20


def membership(labels: torch.Tensor) -> torch.Tensor:
    """Assign the [N] class labels to [N] seeded groups with near-identical class counts."""
    assignments = torch.empty_like(labels)
    random = torch.Generator().manual_seed(1512)
    offset = 0
    for category in range(10):
        indices = torch.where(labels == category)[0]
        order = indices[torch.randperm(len(indices), generator=random)]
        assignments[order] = (torch.arange(len(order)) + offset) % FOLDS
        offset += len(order)
    assert offset == SAMPLES
    counts = assignments.bincount()
    assert len(counts) == FOLDS and counts.max() - counts.min() <= 1
    return assignments


def load_features(space: str, name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Get [N,D] reference and generated features, [N] labels and the original full distance."""
    directory = RESULTS / name
    if space == "clip":
        real = torch.load(CACHE / "clip_large_14_real.pt", weights_only=True, map_location="cpu")[
            "features"
        ]
        data = torch.load(
            directory / f"clip_large_14_{name}.pt", weights_only=True, map_location="cpu"
        )
        expected = json.loads((RESULTS / "clip_large_14.json").read_text())["results"][name][
            "fd_clip"
        ]
    else:
        real = torch.load(FEATURES, weights_only=True, map_location="cpu", mmap=True)["real"]
        data = torch.load(
            directory / f"{MINUTES[-1]:02d}min_features.pt", weights_only=True, map_location="cpu"
        )
        expected = json.loads((directory / "metrics.json").read_text())["points"][-1]["fid"]
    assert data["features"].shape == real.shape and len(real) == SAMPLES
    return real.double(), data["features"].double(), data["labels"], expected


def distances(
    reference: torch.Tensor, generated: torch.Tensor, folds: torch.Tensor, smoke: bool
) -> list[float]:
    """From two [N,D] fp64 feature matrices and [N] folds get full and delete-one-group distances."""
    real_mean = reference.mean(0)
    covariance = torch.cov(reference.T)
    eigen, basis = torch.linalg.eigh(covariance)
    assert eigen.min() > -1e-8
    transform = basis * eigen.clamp_min(0).sqrt()
    generated = generated - real_mean
    count, width = generated.shape
    total = generated.sum(0)
    second = generated.T @ generated

    def compute(n: int, aggregate: torch.Tensor, products: torch.Tensor) -> float:
        """Sample count, sum [D] and second moment sum [D,D] to Fréchet distance."""
        mean = aggregate / n
        cov = (products - n * torch.outer(mean, mean)) / (n - 1)
        symmetric = transform.T @ cov @ transform
        values = torch.linalg.eigvalsh(symmetric)
        assert values.shape == (width,) and values.min() > -1e-8
        trace = values.clamp_min(0).sqrt().sum()
        return float(mean.square().sum() + cov.trace() + covariance.trace() - 2 * trace)

    values = [compute(count, total, second)]
    for index in range(1 if smoke else FOLDS):
        part = generated[folds == index]
        values.append(compute(count - len(part), total - part.sum(0), second - part.T @ part))
    return values


def process(name: str, smoke: bool) -> None:
    output = {}
    previous = None
    for space in ("clip", "inception"):
        reference, generated, labels, expected = load_features(space, name)
        if previous is not None:
            assert torch.equal(labels, previous)
        previous = labels
        values = distances(reference, generated, membership(labels), smoke)
        print(name, space, expected, values[0], min(values[1:]), max(values[1:]), flush=True)
        assert abs(values[0] - expected) < 0.002
        output[space] = values
    if not smoke:
        write_json(
            RESULTS / name / "distance_folds.json", dict(labels=previous.tolist(), distances=output)
        )


def summarize() -> None:
    data = {
        name: json.loads((RESULTS / name / "distance_folds.json").read_text()) for name in VAE_NAMES
    }
    assert len({tuple(row["labels"]) for row in data.values()}) == 1
    report = {}
    for space in ("clip", "inception"):
        points = {
            name: torch.tensor(spec["distances"][space], dtype=torch.float64)
            for name, spec in data.items()
        }
        assert all(len(series) == FOLDS + 1 for series in points.values())
        for i, base in enumerate(VAE_NAMES):
            for name in VAE_NAMES[i + 1 :]:
                change = points[name] - points[base]
                subset = change[1:]
                se = ((FOLDS - 1) / FOLDS * (subset - subset.mean()).square().sum()).sqrt()
                pair = f"{name}_minus_{base}"
                record = dict(
                    full=float(change[0]),
                    minimum=float(subset.min()),
                    maximum=float(subset.max()),
                    negative=int((subset < 0).sum()),
                    jackknife_se=float(se),
                )
                print(space, pair, *[round(x, 4) for x in record.values()])
                report.setdefault(space, {})[pair] = record
    write_json(RESULTS / "distance_stability.json", dict(folds=FOLDS, changes=report))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=VAE_NAMES)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.model is not None:
        process(args.model, args.smoke)
    else:
        assert not args.smoke
        summarize()


if __name__ == "__main__":
    main()
