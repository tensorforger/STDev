"""Measure gradient agreement of two translator objectives in a fitted shared network."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from transfer_blocks import PHASE, ROOT, SEED, TIMES, batch, component

SOURCES = ("qwen", "flux")
BATCH = len(TIMES)
DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "transfer_gradients"


def category(name: str) -> str:
    """Assign common weights to disjoint groups, excluding source-specific heads."""
    if name.startswith(("source_encoder.inputs.", "conditioning.offset.")):
        return "private"
    if name.startswith("source_encoder."):
        return "source"
    if name.startswith("input_conv."):
        return "input"
    if name.startswith("output"):
        return "output"
    return component(name)


def gradient(
    network: nn.Module, data: tuple[torch.Tensor, ...], source_name: str, offset: int
) -> float:
    """Accumulate the mean loss gradient for four full frames.

    Data contains source [N,C,H,W], base, noisy sample and velocity target
    [N,32,128,128] in standardized FP32 coordinates, plus [N] noise levels.
    """
    source, base, samples, velocity, sigmas = data
    network.zero_grad(set_to_none=True)
    total = 0.0
    for index in range(offset, offset + BATCH):
        window = slice(index, index + 1)
        features = network.source_encoder(source[window], source_name)
        output = network.evaluate_paths(
            samples[window],
            sigmas[window],
            features,
            base[window],
            (len(network.blocks),),
            source_name,
        )[0]
        loss = functional.mse_loss(output, velocity[window]) / BATCH
        loss.backward()
        total += loss.item()
    return total


def assess(matrices: torch.Tensor) -> dict:
    """Analyze the [2N,2N] Gram matrix for N mean gradients per source without any parameter weighting."""
    if matrices.ndim != 2 or matrices.size(0) != matrices.size(1) or matrices.size(0) % 2:
        raise ValueError(matrices.shape)
    size = matrices.size(0) // 2
    norm = matrices.diagonal().sqrt()
    if not norm.isfinite().all() or norm.min().item() <= 0:
        raise ValueError("Invalid shared gradient norm")
    cosine = matrices / norm[:, None] / norm[None, :]
    torch.testing.assert_close(cosine.diagonal(), torch.ones_like(norm))
    if cosine.abs().max().item() > 1.00001:
        raise ValueError("Invalid cosine matrix")
    cross = cosine[:size, size:]
    aligned = cross.diagonal()
    distinct = ~torch.eye(size, dtype=torch.bool)
    shifted = cross[distinct]
    x = matrices[:size, :size].mean().clamp_min(0).sqrt()
    y = matrices[size:, size:].mean().clamp_min(0).sqrt()
    return dict(
        paired_median=aligned.quantile(0.5).item(),
        paired_negative=int((aligned < 0).sum()),
        distinct_median=shifted.quantile(0.5).item(),
        distinct_negative=int((shifted < 0).sum()),
        same_qwen=cosine[:size, :size][distinct].quantile(0.5).item(),
        same_flux=cosine[size:, size:][distinct].quantile(0.5).item(),
        average_cosine=(matrices[:size, size:].mean() / x / y).item(),
        mean_norm_ratio=(y / x).item(),
        squared_norm=matrices.diagonal().mean().item(),
        gram=matrices.tolist(),
    )


def measure(name: str, checkpoint: str, count: int) -> dict:
    start = time.monotonic()
    run = load_run(ROOT / f"run_{name}.py")
    module = sys.modules[run.get_name()]
    if module.SOURCES != SOURCES or run.steps != 30:
        raise ValueError("Use a two-source translator flow model")
    weights = run.directory() / "checkpoints" / f"{checkpoint}.safetensors"
    network = module.Network(module.DEPTH).eval()
    network.load_state_dict(load_file(weights))
    groups = {}
    for key, parameter in network.named_parameters():
        group = category(key)
        if group != "private":
            groups.setdefault(group, []).append(parameter)
    sizes = {key: sum(p.numel() for p in parameters) for key, parameters in groups.items()}
    rows = 2 * count // BATCH
    gradients = {key: torch.empty(rows, size) for key, size in sizes.items()}
    losses = {source: [] for source in SOURCES}
    i = 0
    for source in SOURCES:
        data = batch(source, count)
        for offset in range(0, count, BATCH):
            loss = gradient(network, data, source, offset)
            if not np.isfinite(loss):
                raise ValueError("Nonfinite velocity loss")
            losses[source].append(loss)
            for key, parameters in groups.items():
                gradients[key][i].copy_(torch.cat([p.grad.flatten() for p in parameters]))
            i += 1
    products = {}
    for key, array in gradients.items():
        product = torch.zeros(rows, rows, dtype=torch.float64)
        for section in array.split(262144, 1):
            values = section.double()
            product.addmm_(values, values.T)
        products[key] = product
    products["shared"] = sum(products.values())
    stats = {key: assess(matrix) for key, matrix in products.items()}
    for key, values in stats.items():
        values["norm_fraction"] = values["squared_norm"] / stats["shared"]["squared_norm"]
    return dict(
        run=name,
        checkpoint=checkpoint,
        sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        seed=SEED,
        count=count,
        times=TIMES,
        losses=losses,
        parameters=sizes,
        metrics=stats,
        seconds=time.monotonic() - start,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("0044", "0046"))
    parser.add_argument(
        "--checkpoint", choices=("minute_05", "minute_15", "model"), default="model"
    )
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    if args.count < 2 * BATCH or args.count % BATCH:
        parser.error("Choose at least two batches of four images")
    report = measure(args.run, args.checkpoint, args.count)
    DESTINATION.mkdir(exist_ok=True, parents=True)
    file = DESTINATION / f"{args.run}_{args.checkpoint}_{args.count}.json"
    file.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(file.name, round(report["seconds"], 2), "s")
    for group, record in report["metrics"].items():
        print(
            group, " ".join(f"{key}={value:.5g}" for key, value in record.items() if key != "gram")
        )


if __name__ == "__main__":
    main()
