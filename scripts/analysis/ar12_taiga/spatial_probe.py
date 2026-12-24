"""Check whether feature discrepancies generalize between two disjoint groups of training crops."""

import argparse
import json
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name / "spatial"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(PHASE))
from distribution_v1 import groups
from gradient_probe import pairs
from jitter_v1 import shift_rgb
from moments_v1 import matching_matrix, symmetric
from supported_v1 import supported_crop
from teaching_v1 import Semantic, render


def tokens(layers: tuple[Tensor, ...]) -> Tensor:
    """Four [B,256,384] normalized token fields to [24,B,16,16,64] in channel RMS units."""
    return torch.cat([groups(x, 64) for x in layers]).reshape(24, -1, 16, 16, 64)


def variants(features: Tensor) -> dict[str, Tensor]:
    """Spatial summaries from [K,B,16,16,D] to grouped features [K,N,D] with N spatial samples."""
    result = {"tokens": features.flatten(1, 3)}
    for edge in (2, 4, 16):
        split = features.unflatten(2, (16 // edge, edge)).unflatten(4, (16 // edge, edge))
        center = split.mean((3, 5), keepdim=True)
        contrast = (split.sub(center).square().mean((3, 5)) + 1e-5).sqrt()
        result[f"mean_{edge}"] = center.flatten(1, 5)
        result[f"spread_{edge}"] = contrast.flatten(1, 3)
        if edge == 2:
            result["residual"] = split.sub(center).flatten(1, 5)
    return result


def estimate(values: Tensor) -> Tensor:
    """[K,N,D] data to a packed uncentered moment and mean [K,D+1,D]."""
    moment = values.mT @ values / values.shape[1]
    return torch.cat([moment, values.mean(1, keepdim=True)], 1)


def fit(stats: Tensor) -> tuple[Tensor, Tensor]:
    """Return displacement [K,D,D] matrix and [K,1,D] bias from [2K,D+1,D] statistics."""
    eye = torch.eye(stats.shape[-1], dtype=stats.dtype)
    means = stats[:, -1:]
    covariance = symmetric(stats[:, :-1] - means.mT @ means) + 0.05 * eye
    current, reference = covariance.chunk(2)
    direction = matching_matrix(current, reference, eye, 20)
    location, desired = means.chunk(2)
    return (eye - direction).float(), (location @ direction - desired).float()


def cosine(first: Tensor, second: Tensor) -> Tensor:
    """Cosine between two image-space or feature-space derivatives of identical shape."""
    return functional.cosine_similarity(first.flatten(), second.flatten(), dim=0)


def compare(pixel: Tensor, target: Tensor, features: Tensor, fits: list[dict]) -> dict:
    """Signed [B,3,256,256] RGB pair and grouped [24,B,16,16,64] tokens to transfer metrics."""
    items = variants(features)
    actual = variants(target)
    output = {}
    basis = None
    for name, x in items.items():
        derivs = []
        vectors = []
        for mapping in fits:
            matrix, bias = mapping[name]
            residual = x @ matrix + bias
            direction = residual.detach()
            destination = x.detach() - direction
            loss = ((x - destination).square().mean() + 1e-5).sqrt()
            gradient = torch.autograd.grad(loss, pixel, retain_graph=True)[0]
            derivs.append(gradient)
            vectors.append(direction)
        change = torch.stack(vectors).mean(0)
        rms = change.square().mean().sqrt()
        average = torch.stack(derivs).mean(0)
        if basis is None:
            basis = average
        output[name] = torch.stack(
            [
                rms,
                cosine(*vectors),
                cosine(*derivs),
                cosine(average, basis),
                cosine(change, x.detach() - actual[name]),
                average.square().mean().sqrt() * average.numel(),
            ]
        ).detach()
    return output


def run(number: int, split: int, verify: int, batch: int, seed: int) -> None:
    """Estimate two predictors of displacement, then compare their derivatives on fresh training crops."""
    if batch <= 0 or split % batch or verify % batch or split < batch or verify < batch:
        raise ValueError((split, verify, batch))
    trial = load_run(PHASE / "runs" / f"run_{number:04d}.py")
    model = trial.plan.build(False)
    model.load_state_dict(
        load_file(trial.plan.output() / "checkpoints" / "model.safetensors"), strict=True
    )
    model.eval().requires_grad_(False).to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    semantic = Semantic()
    torch.manual_seed(seed)
    jitter = torch.Generator().manual_seed(seed + 1)
    estimates = [defaultdict(list), defaultdict(list)]
    scores = defaultdict(list)
    for start in range(0, 2 * split + verify, batch):
        testing = start >= 2 * split
        image, codes, frame, origins = pairs(trial.source, start, batch, torch.device("cpu"))
        with torch.no_grad():
            prediction = supported_crop(
                partial(render, model), codes, frame, origins, model.stride, 64
            ).float()
        offsets = torch.randint(-8, 8, (batch, 2), generator=jitter)
        target = tokens(semantic.patches(shift_rgb(image, offsets)))
        pixel = shift_rgb(prediction, offsets).detach().requires_grad_(testing)
        predicted = tokens(semantic.patches(pixel))
        if not testing:
            for name, data in variants(torch.cat([predicted, target], dim=0)).items():
                estimates[start // split][name].append(estimate(data).double())
            continue
        if start == 2 * split:
            fits = [
                {key: fit(torch.stack(values).mean(0)) for key, values in stats.items()}
                for stats in estimates
            ]
        for key, values in compare(pixel, target, predicted, fits).items():
            scores[key].append(values)
    names = (
        "rms",
        "transport_cosine",
        "derivative_cosine",
        "token_cosine",
        "paired_cosine",
        "strength",
    )
    results = {}
    for key, values in scores.items():
        stats = torch.stack(values).mean(0)
        if not torch.isfinite(stats).all():
            raise FloatingPointError((number, key))
        results[key] = dict(zip(names, stats.tolist(), strict=True))
        print(number, key, *(f"{v:.4f}" for v in stats), flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output = OUTPUT / f"{number:04d}_{split}_{verify}_b{batch}_{seed}.json"
    output.write_text(
        json.dumps(
            dict(run=number, split=split, verify=verify, batch=batch, seed=seed, results=results),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--split", type=int, default=128)
    parser.add_argument("--verify", type=int, default=32)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=86732)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.run, args.split, args.verify, args.batch, args.seed)


if __name__ == "__main__":
    main()
