"""Measure the effect of spatial context on matched translator samples without decoding."""

import argparse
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
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
from coupling import COUNT, FOLDER, PHASE, SUITE, inputs

POSITIONS = [0, 10, 20, 31]


def features_with_reference_statistics(
    encoder: nn.Module, source: torch.Tensor, crop: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run full [B,C,H,W] and local [B,C,H/4,W/4] inputs using full-image GroupNorm statistics.

    Return [B,D,128,128] full features and [B,D,32,32] crop features before the velocity stack.
    """
    statistics = {}

    def remember(layer: nn.GroupNorm, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        """Record [B,G,1] mean and variance of the [B,C,H,W] activation in each channel group."""
        grouped = args[0].reshape(len(output), layer.num_groups, -1)
        statistics[layer] = torch.var_mean(grouped, dim=2, correction=0, keepdim=True)

    def reuse(
        layer: nn.GroupNorm, args: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> torch.Tensor:
        """Recompute a [B,C,H,W] affine normalization using recorded [B,G,1] moments."""
        variance, mean = statistics[layer]
        grouped = args[0].reshape(len(output), layer.num_groups, -1)
        normalized = ((grouped - mean) * torch.rsqrt(variance + layer.eps)).view_as(output)
        return normalized * layer.weight[None, :, None, None] + layer.bias[None, :, None, None]

    groups = [module for module in encoder.modules() if isinstance(module, nn.GroupNorm)]
    handles = [layer.register_forward_hook(remember) for layer in groups]
    try:
        full = encoder(source)
    finally:
        for handle in handles:
            handle.remove()
    handles = [layer.register_forward_hook(reuse) for layer in groups]
    try:
        local = encoder(crop)
    finally:
        for handle in handles:
            handle.remove()
    return full, local


@torch.no_grad()
def analyze(run_id: str, checkpoint: str, decompose: bool = False) -> dict:
    run = load_run(RESEARCH_DIRECTORY / PHASE / "runs" / f"run_{run_id}.py")
    name = run.source
    assert name in ("qwen", "flux")
    module = sys.modules[run.get_name()]
    model = module.Network(module.DEPTH).eval()
    model.load_state_dict(load_file(run.directory() / "checkpoints" / f"{checkpoint}.safetensors"))
    table = load_file(TRAINING_DATA_DIRECTORY / "ayvae_4klsdb_20k" / f"{name}.safetensors")
    indices = np.linspace(0, 999, COUNT, dtype=int)[POSITIONS]

    def read(key: str) -> torch.Tensor:
        """Full FP32 [4,C,H,W] Axis codes on CPU."""
        array = np.load(BENCHMARK_DATA_DIRECTORY / SUITE / f"{key}_rgb.npy", mmap_mode="r")
        return torch.from_numpy(array[indices])

    raw = read(name)
    target = read("ay")
    source = (raw - table["source_center"]) / table["source_scale"]
    anchor = functional.conv2d(raw, table["kernel"], table["bias"], padding=1)
    if name == "qwen":
        anchor = functional.pixel_shuffle(anchor, 2)
    base = (anchor - table["center"]) / table["scale"]
    crop_source, crop_base, crop_noise = [v[::2][POSITIONS] for v in inputs(name)]
    bounds = slice(48, 80)

    def center(values: torch.Tensor) -> torch.Tensor:
        """[B,C,128,128] HR codes to their central [B,C,32,32] crop."""
        return values[:, :, bounds, bounds]

    torch.testing.assert_close(center(base), crop_base, atol=2e-5, rtol=1e-4)
    if name == "qwen":
        torch.testing.assert_close(source[:, :, 24:40, 24:40], crop_source)
    else:
        torch.testing.assert_close(center(source), crop_source)
    samples = torch.randn(base.shape, generator=torch.Generator().manual_seed(412))
    center(samples).copy_(crop_noise)
    times = torch.linspace(1.0, 0.0, 5)
    times = 1.25 * times / (1 + 0.25 * times)

    def generate(
        noise: torch.Tensor, features: torch.Tensor, baseline: torch.Tensor
    ) -> torch.Tensor:
        """[B,32,H,W] noise and base and [B,D,H,W] features to [B,32,H,W] raw residual."""
        values = noise.clone()
        previous = previous_delta = None
        for sigma, delta in zip(times[:-1], times.diff()):
            velocity = model.velocity(values, sigma.expand(len(values)), features, baseline)
            update = velocity
            if previous is not None:
                update = velocity + 0.55 * (delta / previous_delta) * (velocity - previous)
            values.add_(delta * update)
            previous, previous_delta = velocity, delta
        return values * table["residual"]

    if decompose:
        features, aligned = features_with_reference_statistics(
            model.source_encoder, source, crop_source
        )
    else:
        features = model.source_encoder(source)
    prediction = generate(samples, features, base) + anchor
    cropped = load_file(FOLDER / f"{run_id}_{checkpoint}_4_1.25_c0.55.safetensors")["residual"][
        POSITIONS, 0
    ]
    local = cropped * table["residual"] + center(anchor)
    error = (prediction - target).square()
    positions = torch.arange(128)
    distances = torch.minimum(positions, 127 - positions)
    border = torch.minimum(distances[:, None], distances[None, :])
    result = dict(
        run=run_id,
        checkpoint=checkpoint,
        source=name,
        indices=indices.tolist(),
        raw_base_mse=float((anchor - target).square().mean()),
        raw_mse=float(error.mean()),
        center_mse=float(center(error).mean()),
        local_mse=float((local - center(target)).square().mean()),
        context_mse=float((local - center(prediction)).square().mean()),
        bias=float((prediction - target).mean((0, 2, 3)).abs().max()),
        border_mse={
            f"{first}-{last}": float(error[:, :, (border >= first) & (border < last)].mean())
            for first, last in ((0, 1), (1, 4), (4, 8), (8, 16), (16, 32), (32, 64))
        },
    )
    if decompose:
        for label, local_features in (
            ("normalization", aligned),
            ("features", center(features).contiguous()),
        ):
            restored = generate(crop_noise, local_features, crop_base) + center(anchor)
            result[label + "_mse"] = float((restored - center(target)).square().mean())
            result[label + "_context_mse"] = float((restored - center(prediction)).square().mean())
            result[label + "_feature_error"] = float(
                (local_features - center(features)).norm() / center(features).norm()
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument("--decompose", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    report = analyze(args.run, args.checkpoint, args.decompose)
    report["seconds"] = time.monotonic() - start
    folder = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / ("context_parts" if args.decompose else "context")
    folder.mkdir(exist_ok=True, parents=True)
    (folder / f"{args.run}_{args.checkpoint}.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
