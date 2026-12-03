"""
Benchmark of one 2x image latent upscaler run file (or a non-learned reference) on a suite of
`stdev.benchmark.latent_upscale` (flux2, qwen_image_2_1, ming_image).

Order: peak memory of the eager single forward -> compile -> single forward latency (batch 1) -> end-to-end latency
(full `upscale` + decode, batch 1, info only) -> eager reload -> quality on all 1000 images.

Results: research runs -> `outputs/research/<phase>/<run>/benchmark/`, references ->
`outputs/benchmarks/<set>/reference_<name>/` (`metrics.json` + the first NUM_SAVED_IMAGES predictions in `images/`).

Run:
    python scripts/benchmarks/latent_upscale.py --suite flux2 --run research/ar03_flux2/runs/run_0000.py
    python scripts/benchmarks/latent_upscale.py --suite flux2 --reference oracle
    python scripts/benchmarks/latent_upscale.py --suite flux2 --prepare-cache
    python scripts/benchmarks/latent_upscale.py --suite flux2 --run ... --smoke     # 16 images, nothing is written
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch

from stdev.benchmark.image_quality import build_fid_evaluator, evaluate_quality
from stdev.benchmark.latent_upscale import (
    OUTPUT_PIXEL_SIZE,
    REFERENCES,
    SUITES,
    latent_predictor,
    load_benchmark_set,
    load_decoder,
    reference_predictor,
)
from stdev.benchmark.profiling import measure_latency, measure_model_memory
from stdev.benchmark.run_files import load_run, phase_of
from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, research_run_directory

MEMORY_ITERATIONS = 3
WARMUP_ITERATIONS = 10
LATENCY_ITERATIONS = 100
END_TO_END_ITERATIONS = 20
SMOKE_NUM_SAMPLES = 16
SMOKE_ITERATIONS = 2
NUM_SAVED_IMAGES = 32


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=tuple(SUITES), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path, help="research run file")
    group.add_argument("--reference", choices=REFERENCES)
    group.add_argument("--prepare-cache", action="store_true", help="Only fill the FID statistics cache.")
    parser.add_argument("--decoder", default=None, help="Decoder name of the suite; non-default decoders add a suffix.")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    suite = SUITES[arguments.suite]
    decoder_name = arguments.decoder or suite.default_decoder
    smoke = arguments.smoke
    benchmark_set = load_benchmark_set(suite, max_samples=SMOKE_NUM_SAMPLES if smoke else None)
    with tempfile.TemporaryDirectory() as temporary_directory:
        statistics_directory = Path(temporary_directory) / "cache" if smoke else suite.statistics_directory
        if arguments.prepare_cache:
            build_fid_evaluator(benchmark_set, statistics_directory, OUTPUT_PIXEL_SIZE)
            return

        efficiency: dict[str, float] = {}
        run = None
        latents = torch.randn(1, suite.latent_channels, suite.input_latent_size, suite.input_latent_size, device="cuda")
        if arguments.run is not None:
            run = load_run(arguments.run)
            name = run.get_name()
            results_directory = research_run_directory(phase_of(arguments.run), name) / "benchmark"
            iterations = SMOKE_ITERATIONS if smoke else MEMORY_ITERATIONS
            efficiency.update(
                measure_model_memory(run.prepare_to_benchmark, lambda: run.single_forward(latents), iterations)
            )
            if not smoke:
                run.compile()
            single = measure_latency(
                lambda: run.single_forward(latents),
                0 if smoke else WARMUP_ITERATIONS,
                SMOKE_ITERATIONS if smoke else LATENCY_ITERATIONS,
            )
            efficiency["latency_ms_p95"] = single["p95"]
            efficiency["latency_ms_mean"] = single["mean"]
        else:
            name = f"reference_{arguments.reference}"
            results_directory = BENCHMARK_OUTPUTS_DIRECTORY / suite.set_name / name
        if decoder_name != suite.default_decoder:
            results_directory = results_directory.with_name(f"{results_directory.name}_{decoder_name}_decoder")

        decode = load_decoder(suite, decoder_name)
        if run is not None:
            end_to_end = measure_latency(
                lambda: decode(run.upscale(latents)),
                0 if smoke else 3,
                SMOKE_ITERATIONS if smoke else END_TO_END_ITERATIONS,
            )
            efficiency["end_to_end_latency_ms_p95"] = end_to_end["p95"]
            if not smoke:
                torch._dynamo.reset()
            run.prepare_to_benchmark()

        if smoke:
            results_directory = Path(temporary_directory) / "results"
        if results_directory.exists():
            shutil.rmtree(results_directory)
        results_directory.mkdir(parents=True)
        latent_errors: list[float] = []
        if run is not None:
            predictor = latent_predictor(run.upscale, decode, benchmark_set, suite, latent_errors)
        else:
            predictor = reference_predictor(arguments.reference, decode, benchmark_set)
        quality = evaluate_quality(
            predictor,
            benchmark_set,
            build_fid_evaluator(benchmark_set, statistics_directory, OUTPUT_PIXEL_SIZE),
            OUTPUT_PIXEL_SIZE,
            results_directory / "images",
            NUM_SAVED_IMAGES,
        )
        if latent_errors:
            quality["latent_mse_hr"] = sum(latent_errors) / len(latent_errors)

        metrics = {
            "settings": {
                "name": name,
                "suite": suite.name,
                "decoder": decoder_name,
                "smoke": smoke,
                "num_samples": len(benchmark_set),
            },
            "quality": quality,
            "efficiency": efficiency,
        }
        if not smoke:
            (results_directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
