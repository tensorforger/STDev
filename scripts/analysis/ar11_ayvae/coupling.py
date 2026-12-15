"""Measure fidelity to matched teacher draws and conditional spread on fixed Axis crops or full images."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

PHASE = "ar11_ayvae"
SUITE = "axis_v1_1k_ayvae"
FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "coupling"
COUNT = 32
FULL_COUNT = 8


def crops(name: str, margin: int = 0, full: bool = False) -> torch.Tensor:
    """CPU FP32 [N,C,H,W] codes, 32 centers at 16² or 32² plus margin, or 8 full frames at 64² or 128²."""
    maps = np.load(BENCHMARK_DATA_DIRECTORY / SUITE / f"{name}_rgb.npy", mmap_mode="r")
    if full:
        return torch.from_numpy(maps[np.linspace(0, 999, FULL_COUNT, dtype=int)])
    factor = 1 if name in ("low", "qwen") else 2
    bounds = slice(24 * factor - margin, 40 * factor + margin)
    return torch.from_numpy(maps[np.linspace(0, 999, COUNT, dtype=int), :, bounds, bounds])


def inputs(
    name: str = "low", full: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two draws per image. [2N,C,h,w] source, [2N,32,H,W] base and unit Gaussian, CPU FP32."""
    table = load_file(TRAINING_DATA_DIRECTORY / "ayvae_4klsdb_20k" / f"{name}.safetensors")
    if name == "low":
        source = ((crops(name, full=full) - table["center"]) / table["scale"]).repeat_interleave(
            2, dim=0
        )
        base = functional.interpolate(source, scale_factor=2, mode="bilinear", align_corners=False)
    else:
        values = crops(name, margin=1, full=full)
        interior = values if full else values[:, :, 1:-1, 1:-1]
        source = (interior - table["source_center"]) / table["source_scale"]
        base = functional.conv2d(values, table["kernel"], table["bias"], padding=int(full))
        if name == "qwen":
            base = functional.pixel_shuffle(base, 2)
        base = (base - table["center"]) / table["scale"]
        source = source.repeat_interleave(2, dim=0)
        base = base.repeat_interleave(2, dim=0)
    noise = torch.randn(base.shape, generator=torch.Generator().manual_seed(411))
    return source, base, noise


@torch.no_grad()
def generate(
    name: str,
    checkpoint: str,
    steps: int | None,
    shift: float | None,
    effort: int | None = None,
    correction: float = 0.0,
    full: bool = False,
    temperature: float = 1.0,
) -> Path:
    """Cache paired residual draws with the checkpoint digest."""
    start = time.monotonic()
    run = load_run(RESEARCH_DIRECTORY / PHASE / "runs" / f"run_{name}.py")
    assert run.source in ("low", "flux", "qwen")
    module = sys.modules[run.get_name()]
    path = run.directory() / "checkpoints" / f"{checkpoint}.safetensors"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    steps = steps or run.steps
    shift = shift or run.shift
    if getattr(module, "DETERMINISTIC", False):
        if steps != 1:
            raise ValueError("Deterministic translators require one call")
        temperature = 0.0
    suffix = f"_e{effort}" if effort is not None else ""
    if correction:
        suffix += f"_c{correction:g}"
    if temperature != 1.0:
        suffix += f"_t{temperature:g}"
    if hasattr(module, "SOURCES"):
        suffix += f"_{run.source}"
    folder = FOLDER / "full" if full else FOLDER
    output = folder / f"{name}_{checkpoint}_{steps}_{shift:g}{suffix}.safetensors"
    metadata = output.with_suffix(".json")
    if (
        output.is_file()
        and metadata.is_file()
        and json.loads(metadata.read_text())["sha256"] == digest
    ):
        return output
    state = load_file(path)
    if hasattr(module, "extract"):
        effort = effort or run.efforts[0]
        model = module.extract(effort, state).eval()
    else:
        model = module.Network(effort or module.DEPTH).eval()
        model.load_state_dict({key: state[key] for key in model.state_dict()})
    if hasattr(module, "inference_level"):
        model.conditioning.inference_level = module.inference_level(steps)
    endpoint = getattr(module, "PREDICT_ENDPOINT", False) or effort in getattr(
        module, "ENDPOINT_EFFORTS", ()
    )
    samples = []
    times = torch.linspace(1.0, 0.0, steps + 1)
    times = shift * times / (1 + (shift - 1) * times)
    for source, base, noise in zip(*(values.split(4) for values in inputs(run.source, full=full))):
        features = model.source_encoder(source)
        residual = noise * temperature
        previous = previous_delta = None
        for sigma, delta in zip(times[:-1], times.diff()):
            prediction = model.velocity(residual, sigma.expand(len(noise)), features, base)
            if endpoint:
                assert steps == 1
                residual = prediction
            else:
                estimate = prediction
                if previous is not None and correction:
                    estimate = prediction + correction * (delta / previous_delta) * (
                        prediction - previous
                    )
                residual.add_(estimate * delta)
                previous, previous_delta = prediction, delta
        samples.append(residual)
    result = torch.cat(samples).unflatten(0, (-1, 2))
    assert result.isfinite().all()
    folder.mkdir(exist_ok=True, parents=True)
    save_file(dict(residual=result.contiguous()), output)
    record = dict(
        sha256=digest,
        seconds=time.monotonic() - start,
        source=SUITE,
        condition=run.source,
        seed=411,
        steps=steps,
        shift=shift,
        effort=effort,
        correction=correction,
        full=full,
        temperature=temperature,
    )
    metadata.write_text(json.dumps(record, indent=2))
    print(output.name, round(record["seconds"], 1), "s", flush=True)
    return output


def metrics(reference: Path, candidate: Path) -> dict[str, float | None]:
    """Paired errors and variation across the two Gaussian draws in residual units."""

    def condition(path: Path) -> str:
        return json.loads(path.with_suffix(".json").read_text()).get("condition", "low")

    if condition(reference) != condition(candidate):
        raise ValueError("Compare draws only with the same source and residual units")
    parent = load_file(reference)["residual"].double()
    values = load_file(candidate)["residual"].double()
    if values.shape != parent.shape:
        raise ValueError("Use the same image set and crop convention")
    difference = values - parent
    left, right = values.diff(dim=1), parent.diff(dim=1)
    estimated, expected = left.norm(), right.norm()
    return dict(
        mse=difference.square().mean().item(),
        paired_mean_mse=difference.mean(dim=1).square().mean().item(),
        spread=(left.square().mean() / 2).sqrt().item(),
        relative_spread=(estimated / expected).item() if expected else None,
        correlation=((left * right).sum() / estimated / expected).item()
        if estimated and expected
        else None,
    )


def fidelity(candidate: Path) -> dict[str, float]:
    """Raw Ay error of two matched draws and their mean, with the linear or bilinear base for reference."""
    metadata = json.loads(candidate.with_suffix(".json").read_text())
    name = metadata.get("condition", "low")
    full = metadata.get("full", False)
    table = load_file(TRAINING_DATA_DIRECTORY / "ayvae_4klsdb_20k" / f"{name}.safetensors")
    _, base, _ = inputs(name, full=full)
    values = load_file(candidate)["residual"].double()
    target = crops("ay", full=full).unsqueeze(1)
    baseline = base[::2, None].double() * table["scale"] + table["center"]
    predicted = values * table["residual"] + baseline
    return dict(
        base_mse=(baseline - target).square().mean().item(),
        raw_mse=(predicted - target).square().mean().item(),
        averaged_mse=(predicted.mean(1, keepdim=True) - target).square().mean().item(),
        raw_spread=(predicted.diff(dim=1).square().mean() / 2).sqrt().item(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--shift", type=float)
    parser.add_argument("--effort", type=int)
    parser.add_argument("--correction", type=float, default=0.0)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--references", nargs="*", default=[])
    parser.add_argument("--fidelity", action="store_true")
    arguments = parser.parse_args()
    output = generate(
        arguments.run,
        arguments.checkpoint,
        arguments.steps,
        arguments.shift,
        arguments.effort,
        arguments.correction,
        arguments.full,
        arguments.temperature,
    )
    if arguments.fidelity:
        print(output.stem, fidelity(output), flush=True)
    for filename in arguments.references:
        reference = output.parent / f"{filename}.safetensors"
        print(output.stem, reference.stem, metrics(reference, output), flush=True)


if __name__ == "__main__":
    main()
