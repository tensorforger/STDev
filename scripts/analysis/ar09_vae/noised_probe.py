"""Measure how much Imagenette class signal a common latent noising schedule preserves."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from channel_probe import OUTPUT as CLEAN
from channel_probe import basis, invariant_scores, rotate, statistics, views
from common import VALIDATION, cache_file, labels, write_json
from spatial_basis import BASIS, MODES

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "noised_probe"
LEVELS = (0.0, 0.25, 0.50, 0.75, 0.9, 1.0)
NOISE_SEEDS = (5498, 5499, 5500)
Stats = tuple[torch.Tensor, torch.Tensor]
Components = tuple[Stats, Stats, torch.Tensor]


def components(x: torch.Tensor, noise: torch.Tensor) -> Components:
    """From two [N,32,16,16] FP32 maps get spatial means [N,32], covariances and cross moments [N,32,32]."""
    assert x.shape == noise.shape
    signal, gaussian = statistics(x), statistics(noise)
    first = x.flatten(2).double() - signal[0].unsqueeze(2)
    second = noise.flatten(2).double() - gaussian[0].unsqueeze(2)
    return signal, gaussian, first @ second.mT / (first.shape[-1] - 1)


def apply_matrix(values: Components, matrix: torch.Tensor) -> Components:
    """Apply a [32,32] pointwise map to the signal only, preserving noise coordinates in each [N,32,32] term."""
    signal, noise, cross = values
    return rotate(signal, matrix.T), noise, matrix @ cross


def interpolate(values: Components, t: float) -> Stats:
    """Moments of (1−t) signal + t noise at each image, using [N,32] means and [N,32,32] products."""
    (x, a), (y, b), cross = values
    return (1 - t) * x + t * y, (1 - t) ** 2 * a + t**2 * b + t * (1 - t) * (cross + cross.mT)


def check() -> None:
    generator = torch.Generator().manual_seed(411)
    a, b = [torch.randn(17, 32, 16, 16, generator=generator) for _ in range(2)]
    transform = torch.linalg.qr(torch.randn(32, 32, generator=generator, dtype=torch.double))[
        0
    ] * torch.linspace(0.2, 1.8, 32)
    values = apply_matrix(components(a, b), transform)
    before = (a.movedim(1, -1).double() @ transform.T).movedim(-1, 1)
    for t in LEVELS:
        expected = statistics((1 - t) * before + t * b.double())
        torch.testing.assert_close(interpolate(values, t), expected, rtol=1e-10, atol=1e-12)


def classify(train: Stats, test: Stats) -> torch.Tensor:
    """Training-only whitening, mean and full covariance ridge to [3925,10] held-out scores."""
    transform, _ = basis(train)
    return invariant_scores(rotate(train, transform), rotate(test, transform))


def matrices(name: str) -> dict[str, torch.Tensor]:
    """Return invertible [32,32] operators applied before isotropic noise."""
    operators = {"native": torch.eye(32, dtype=torch.double)}
    if name in ("0130", "0131"):
        record = json.loads((BASIS / f"{name}.json").read_text())
        cache = torch.load(cache_file(name), weights_only=True, map_location="cpu", mmap=True)
        assert (
            record["weights"] == cache["weights_sha256"]
            and record["dataset"] == cache["dataset_sha256"]
        )
        for mode in MODES:
            operators[mode] = torch.tensor(record[mode]["transform"], dtype=torch.double)
    return operators


@torch.inference_mode()
def measure(name: str, smoke: bool) -> None:
    start = time.monotonic()
    check()
    target = labels(VALIDATION)
    parent = json.loads((CLEAN / f"{name}.json").read_text())
    train, val = views(name)
    assert train.shape == (9469, 32, 16, 16) and val.shape == (3925, 32, 16, 16)
    operators = matrices(name)
    results = {}
    for seed in NOISE_SEEDS[:1] if smoke else NOISE_SEEDS:
        generator = torch.Generator().manual_seed(seed)
        signature = hashlib.sha256()

        def terms(signal: torch.Tensor) -> Components:
            """[N,32,16,16] maps to paired clean and independent white noise moments."""
            noise = torch.randn(signal.shape, generator=generator)
            signature.update(noise.numpy())
            return components(signal, noise)

        left, right = terms(train), terms(val)
        values = {}
        references = {}
        for mode, matrix in operators.items():
            a, b = apply_matrix(left, matrix), apply_matrix(right, matrix)
            points = []
            for t in LEVELS:
                scores = classify(interpolate(a, t), interpolate(b, t))
                predictions = scores.argmax(1)
                if t == 0:
                    assert predictions.tolist() == parent["predictions"]
                if t in (0, 1):
                    if mode == "native":
                        references[t] = scores
                    else:
                        torch.testing.assert_close(scores, references[t], rtol=1e-8, atol=1e-9)
                points.append(
                    dict(
                        t=t,
                        accuracy=float((predictions == target).double().mean()),
                        predictions=predictions.tolist(),
                    )
                )
            values[mode] = points
            print(
                name,
                mode,
                seed,
                *[round(100 * p["accuracy"], 2) for p in points],
                round(time.monotonic() - start, 1),
                flush=True,
            )
        results[str(seed)] = dict(noise=signature.hexdigest(), results=values)
    if not smoke:
        write_json(OUTPUT / f"{name}.json", dict(name=name, levels=LEVELS, draws=results))


def report(names: list[str]) -> None:
    truth = labels(VALIDATION).numpy()
    signatures = []
    white = []
    records = {}
    for name in names:
        row = json.loads((OUTPUT / f"{name}.json").read_text())
        assert row["name"] == name and tuple(row["levels"]) == LEVELS
        signatures.append([r["noise"] for r in row["draws"].values()])
        for mode in matrices(name):
            samples = [r["results"][mode] for r in row["draws"].values()]
            correct = np.array([[p["predictions"] for p in s] for s in samples]) == truth
            assert correct.shape == (len(NOISE_SEEDS), len(LEVELS), len(truth))
            np.testing.assert_allclose(
                correct.mean(2), np.array([[p["accuracy"] for p in s] for s in samples])
            )
            white.append(correct[:, -1])
            score = correct.mean(0)
            records[name, mode] = score
            print(name, mode, *np.round(100 * score.mean(1), 3))
    assert all(v == signatures[0] for v in signatures)
    assert all(np.array_equal(w, white[0]) for w in white)
    for name in names:
        if (name, "smooth") in records:
            delta = 100 * (records[name, "smooth"] - records[name, "rough"])
            print(
                name,
                "smooth minus rough pp",
                *np.round(delta.mean(1), 3),
                "SE",
                *np.round(delta.std(axis=1, ddof=1) / np.sqrt(len(truth)), 3),
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    if args.report:
        report(args.names)
    else:
        for name in args.names:
            measure(name, args.smoke)


if __name__ == "__main__":
    main()
