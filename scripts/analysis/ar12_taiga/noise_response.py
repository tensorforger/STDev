"""Quantify the texture contributed by the internal noise on independent 4KLSDB crops."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.transport import Transport

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
TAIL = BENCHMARK_DATA_DIRECTORY / "taiga_4klsdb_tail"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name / "response"


def energies(draws: Tensor, real: Tensor) -> Tensor:
    """Aggregate variance, reconstruction and gradient powers over all locations and samples.

    args:
        draws: [K,B,3,H,W] signed floating RGB at K independent noise draws, K>=2
        real: [B,3,H,W] signed paired ground truth RGB
    returns:
        statistics: FP64 [5] error, variance, true gradient, predicted gradient, gradient variance
    """
    if len(draws) < 2:
        raise ValueError("At least two draws are required")
    gradient = draws.diff(dim=-1)
    return torch.stack(
        (
            (draws - real).square().mean(),
            draws.var(0).mean(),
            real.diff(dim=-1).square().mean(),
            gradient.square().mean(),
            gradient.var(0).mean(),
        )
    ).double()


def load(number: int, checkpoint: str) -> Bridge | Transport:
    trial = load_run(PHASE / "runs" / f"run_{number:04d}.py")
    initial = checkpoint == "initial"
    model = trial.plan.build(initialize=initial)
    if not isinstance(model, (Bridge, Transport)):
        raise ValueError("Use a stochastic model")
    if not initial:
        model.load_state_dict(
            load_file(trial.plan.output() / "checkpoints" / f"{checkpoint}.safetensors")
        )
    return (
        model.eval()
        .requires_grad_(False)
        .to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    )


@torch.inference_mode()
def check(number: int, checkpoint: str, count: int, draws: int, scale: float, seed: int) -> Path:
    """Compare fixed-noise outputs on the center of each of the first count unseen diagnostic photos."""
    model = load(number, checkpoint)
    frames = np.load(TAIL / f"{model.source}.npy", mmap_mode="c")
    rgb = np.load(TAIL / "rgb.npy", mmap_mode="c")
    if count > len(rgb) or count % 4 or count <= 0 or not 0 <= scale <= 4:
        raise ValueError((count, scale))
    generator = torch.Generator().manual_seed(seed)
    results = []
    for i in range(0, count, 4):
        batch = slice(i, i + 4)
        frame = torch.from_numpy(frames[batch]).to(
            dtype=torch.bfloat16, memory_format=torch.channels_last
        )
        truth = (
            torch.from_numpy(rgb[batch, 384:640, 384:640]).permute(0, 3, 1, 2).float() / 127.5 - 1
        )
        center = slice(384 // model.stride, 640 // model.stride)
        local = frame[:, :, center, center].contiguous(memory_format=torch.channels_last)
        if isinstance(model, Transport):
            grid = model.context(frame)[:, :, 24:40, 24:40].contiguous(
                memory_format=torch.channels_last
            )
            shared = model.guidance(grid)
            base = model.base(frame)[:, :, 48:80, 48:80].contiguous(
                memory_format=torch.channels_last
            )
        else:
            grid = model.condition(frame)[:, :, 24:40, 24:40].contiguous(
                memory_format=torch.channels_last
            )
        samples = []
        for _ in range(draws):
            noise = torch.randn(4, 32, 32, 32, generator=generator) * scale
            if isinstance(model, Transport):
                raw = model.sample(base, shared, noise)
                pixels = model.rgb(model.readout_inputs(local, raw))
            else:
                pixels = model.predict(local, grid, noise)
            pixels = pixels.float().clamp(-1, 1)
            samples.append(pixels[:, :, 32:-32, 32:-32])
        results.append(energies(torch.stack(samples), truth[:, :, 32:-32, 32:-32]))
    error, variance, reference, gradient, spread = torch.stack(results).mean(0)
    stats = dict(
        run=number,
        checkpoint=checkpoint,
        source=model.source,
        count=count,
        draws=draws,
        calls=getattr(model, "calls", 1),
        scale=scale,
        seed=seed,
        error_rms=127.5 * error.sqrt().item(),
        noise_rms=127.5 * variance.sqrt().item(),
        noise_fraction=(variance / error).item(),
        gradient_ratio=(gradient / reference).sqrt().item(),
        gradient_noise=(spread / gradient).item(),
    )
    print(json.dumps(stats, allow_nan=False), flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{number:04d}_{checkpoint}_{count}_{draws}_{scale}_{seed}.json"
    path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=int)
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=81814)
    args = parser.parse_args()
    torch.set_num_threads(10)
    check(args.run, args.checkpoint, args.count, args.draws, args.scale, args.seed)


if __name__ == "__main__":
    main()
