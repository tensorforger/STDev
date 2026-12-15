"""Calibrate short trajectories on fixed 4KLSDB crops against the 30-step teacher."""

import argparse
import hashlib
import json
import sys
import time

import torch
from safetensors.torch import load_file, save_file

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, RESEARCH_DIRECTORY

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar11_ayvae"))
from velocity import PHASE, images

COUNT = 16
SEED = 143
FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "sampler"


def filename(steps: int, shift: float, correction: float, temperature: float) -> str:
    return f"{steps:02d}_{shift:g}_{correction:g}_{temperature:g}"


@torch.no_grad()
def generate(steps: int, shift: float, correction: float, temperatures: list[float]) -> None:
    start = time.monotonic()
    run = load_run(RESEARCH_DIRECTORY / PHASE / "runs" / "run_0000.py")
    module = sys.modules[run.get_name()]
    checkpoint = run.directory() / "checkpoints" / "model.safetensors"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = module.Network(module.DEPTH)
    model.load_state_dict(load_file(checkpoint))
    model.eval()
    source, base, _ = images(COUNT, 16, SEED)
    source = source.repeat_interleave(2, dim=0)
    base = base.repeat_interleave(2, dim=0)
    noise = torch.randn(base.shape, generator=torch.Generator().manual_seed(SEED + 1))
    times = torch.linspace(1.0, 0.0, steps + 1)
    times = shift * times / (1 + (shift - 1) * times)
    FOLDER.mkdir(parents=True, exist_ok=True)
    for temperature in temperatures:
        output = FOLDER / (filename(steps, shift, correction, temperature) + ".safetensors")
        metadata = output.with_suffix(".json")
        if (
            output.is_file()
            and metadata.is_file()
            and json.loads(metadata.read_text())["sha256"] == digest
        ):
            continue
        results = []
        for batch, anchor, latent in zip(source.split(4), base.split(4), noise.split(4)):
            features = model.source_encoder(batch)
            residual = temperature * latent
            previous = previous_delta = None
            for sigma, delta in zip(times[:-1], times.diff()):
                velocity = model.velocity(residual, sigma.expand(len(latent)), features, anchor)
                step = velocity
                if previous is not None and correction:
                    step = velocity + correction * (delta / previous_delta) * (velocity - previous)
                residual.add_(delta * step)
                previous, previous_delta = velocity, delta
            results.append(residual)
        values = torch.cat(results).reshape(COUNT, 2, 32, 32, 32).contiguous()
        assert values.isfinite().all()
        save_file({"residual": values}, output)
        elapsed = time.monotonic() - start
        metadata.write_text(
            json.dumps(
                dict(
                    sha256=digest,
                    seed=SEED,
                    steps=steps,
                    shift=shift,
                    correction=correction,
                    temperature=temperature,
                    images=COUNT,
                    seconds=elapsed,
                ),
                indent=2,
            )
        )
        print(output.name, round(elapsed, 2), flush=True)
        start = time.monotonic()


def summary() -> None:
    reference_path = FOLDER / (filename(30, 2, 0, 1) + ".safetensors")
    reference = load_file(reference_path)["residual"].double()
    digest = json.loads(reference_path.with_suffix(".json").read_text())["sha256"]
    variation = reference.diff(dim=1)
    print("steps_shift_correction_temperature     mse   spread   corr   RMS90   seconds")
    for path in sorted(FOLDER.glob("*.safetensors")):
        record = json.loads(path.with_suffix(".json").read_text())
        assert record["sha256"] == digest and record["seed"] == SEED
        values = load_file(path)["residual"].double()
        delta = values.diff(dim=1)
        error = (values - reference).square()
        stats = (
            error.mean(),
            delta.norm() / variation.norm(),
            (delta * variation).sum() / delta.norm() / variation.norm(),
            error.flatten(1).mean(1).sqrt().quantile(0.90),
        )
        print(
            f"{path.stem:34s}",
            *(round(float(value), 6) for value in stats),
            round(record["seconds"], 1),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--shift", type=float, default=2)
    parser.add_argument("--correction", type=float, default=0)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[1.0])
    parser.add_argument("--summary", action="store_true")
    arguments = parser.parse_args()
    if arguments.summary:
        summary()
    else:
        generate(arguments.steps, arguments.shift, arguments.correction, arguments.temperatures)


if __name__ == "__main__":
    main()
