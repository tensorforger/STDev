"""One Axis protocol for upscalers, translators and their effort settings."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.benchmark.latent_upscale import reference_predictor
from stdev.benchmark.profiling import measure_latency
from stdev.benchmark.run_files import load_run
from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
)

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
from encode_ar11 import AXIS, codec

torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
REFERENCES = ("oracle", "pixel_bicubic", "flux", "qwen")


def read_codes(name: str, count: int) -> torch.Tensor:
    """Raw Ay or wrapper-standardized source [N,C,H,W], FP32 CPU."""
    array = np.load(AXIS / f"{name}_rgb.npy", mmap_mode="c")
    assert len(array) == 1000
    return torch.from_numpy(array[:count])


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", type=Path)
    parser.add_argument("--reference", choices=REFERENCES)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--shift", type=float)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--effort", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument("--label")
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    smoke = arguments.smoke
    count = 8 if smoke else 1000
    data = ImageBenchmarkSet(AXIS, (), count)
    settings = dict(
        dataset=AXIS.name,
        images=count,
        hff=False,
        seed=arguments.seed,
        weights=arguments.checkpoint,
        decoder="ay_rgb_teacher",
        reference=arguments.reference,
    )
    reference = arguments.reference
    vae = codec(reference if reference in ("flux", "qwen") else "ay")

    def decode(codes: torch.Tensor) -> torch.Tensor:
        """FP32 [B,C,H,W] to RGB [B,3,1024,1024] or half size, in [0,1] units."""
        size = 1 if reference == "qwen" else 4
        return torch.cat([vae.decode(part.unsqueeze(2))[:, :3] for part in codes.split(size)])

    if reference:
        destination = BENCHMARK_OUTPUTS_DIRECTORY / AXIS.name / f"reference_{reference}"
        if reference in ("flux", "qwen"):
            settings.update(decoder=reference)
            codes = read_codes(reference, count)

            def predict(indices: torch.Tensor) -> torch.Tensor:
                """[B] CPU indices to native [B,3,1024,1024] RGB in [0,1] units."""
                return decode(codes[indices].cuda())
        else:
            data.latents = dict(
                latents=read_codes("low", count), latents_hr=read_codes("ay", count)
            )
            predict = reference_predictor(reference, decode, data)
        efforts = [None]
    else:
        run = load_run(arguments.run)
        destination = run.directory(smoke)
        efforts = [arguments.effort] if arguments.effort else run.efforts
        settings.update(
            run=run.get_name(),
            source=run.source,
            sampler="Euler",
            steps=arguments.steps or run.steps,
            shift=arguments.shift if arguments.shift is not None else run.shift,
            temperature=arguments.temperature if arguments.temperature is not None else 1.0,
        )
        source = read_codes(run.source, count)
        target = read_codes("ay", count)
    custom = (
        arguments.steps
        or arguments.shift is not None
        or arguments.temperature is not None
        or arguments.effort
        or arguments.seed
        or arguments.checkpoint != "model"
    )
    if custom and not arguments.label:
        parser.error("Use --label for diagnostic settings")
    destination = destination / (
        "smoke" if smoke and reference else "benchmark" if not reference else ""
    )
    if arguments.label:
        destination = destination / arguments.label
    destination.mkdir(parents=True, exist_ok=True)
    results = dict(settings=settings, rows=[])
    if not smoke:
        evaluator = build_fid_evaluator(data, BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024)
    for effort in efforts:
        start = time.monotonic()
        row = dict(effort=effort)
        errors = []
        if not reference:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            sampler = run.sampler(effort, settings, smoke)
            example = source[:1].cuda()
            latency = measure_latency(
                lambda: sampler(example, 1), 2 if smoke else 8, 2 if smoke else 50
            )
            row.update(
                parameters=sampler.parameters,
                forward_ms=latency,
                peak_model_mb=(torch.cuda.max_memory_allocated() - baseline) / 2**20,
            )
            if not smoke:
                row["sample_ms"] = measure_latency(
                    lambda: sampler(example, settings["steps"]), 1, 5
                )

            def predict(indices: torch.Tensor) -> torch.Tensor:
                """[B] CPU indices to generated [B,3,1024,1024] RGB in [0,1] units."""
                prediction = sampler(
                    source[indices].cuda(),
                    min(2, settings["steps"]) if smoke else settings["steps"],
                )
                errors.append((prediction.float() - target[indices].cuda()).square().mean().item())
                return decode(prediction)

        if smoke:
            pixels = predict(torch.arange(count))
            assert pixels.shape == (count, 3, 1024, 1024) and pixels.isfinite().all()
        else:
            row.update(
                evaluate_quality(
                    predict, data, evaluator, 1024, destination / f"images_{effort}", 8
                )
            )
        if errors:
            row["raw_latent_mse"] = float(np.mean(errors))
        if not reference:
            del sampler
        row["evaluation_seconds"] = time.monotonic() - start
        results["rows"].append(row)
        print(row, flush=True)
        (destination / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
