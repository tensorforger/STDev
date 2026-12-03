"""
Benchmark of the H3-Image -> FLUX.2 latent translation set `axis_v1_1k_h3_flux2` (`stdev.benchmark.latent_translation`).

References (decoders applied to the ground truth latents):
    h3            MiniMax-H3-Image decoder (released tiling) on the H3 latents: the baseline to beat
    h3_untiled    same decoder, whole image at once
    ostris        ostris/ostris_h3_image_vae decoder fine-tune (tiled) on the H3 latents
    flux2         FLUX.2 VAE decoder on the FLUX.2 latents of the ground truth: oracle (upper bound of the stack)
    flux2_small   black-forest-labs/FLUX.2-small-decoder (same latent space) on the FLUX.2 latents
    taef2         TAEF2 tiny decoder on the FLUX.2 latents: oracle of the fast stack
Quality on 1000 images -> `outputs/benchmarks/axis_v1_1k_h3_flux2/reference_<name>/metrics.json`; `--speed` adds batch 1
decode latency and total peak VRAM (weights + activations) at 1024 / 2048 / 4096 px.

Research runs (`--run research/<phase>/runs/run_<ID>.py`): speed of `single_forward` (batch 1 at the H3 grids of
1024 / 2048 / 4096 px: eager peak VRAM with weights, then compiled latency), then `translate` (eager) on all 1000 images,
decoded with the FLUX.2 small decoder (`quality`, main) and TAEF2 (`quality_taef2`)
-> `outputs/research/<phase>/<run>/benchmark/metrics.json`.

Run:
    python scripts/benchmarks/latent_translation.py --reference h3 --speed
    python scripts/benchmarks/latent_translation.py --run research/ar06_h3_translator/runs/run_0000.py [--smoke]
    python scripts/benchmarks/latent_translation.py --prepare-cache
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch

from stdev.benchmark.image_quality import build_fid_evaluator, evaluate_quality
from stdev.benchmark.latent_translation import (
    IMAGE_SIZE,
    REFERENCES,
    SET_NAME,
    STATISTICS_DIRECTORY,
    TRANSLATOR_DECODERS,
    VAE_DTYPE,
    load_benchmark_set,
    load_decoder,
    make_latent_predictor,
    measure_decoder_speed,
    measure_translator_speed,
    translate_set,
)
from stdev.benchmark.run_files import load_run, phase_of
from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, research_run_directory

SMOKE_NUM_SAMPLES = 16
NUM_SAVED_IMAGES = 32


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--reference", choices=REFERENCES)
    group.add_argument("--run", type=Path, help="research run file implementing the translator interface")
    group.add_argument("--prepare-cache", action="store_true", help="Only fill the FID statistics cache.")
    parser.add_argument("--speed", action="store_true", help="Also measure latency / VRAM at 1024-4096 px.")
    parser.add_argument("--speed-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def benchmark_run(run_path: Path, smoke: bool) -> None:
    translator = load_run(run_path)
    name = translator.get_name()
    metrics: dict = {"settings": {"name": name, "smoke": smoke, "decoder_dtype": str(VAE_DTYPE)}}
    metrics["speed"] = measure_translator_speed(translator, smoke)
    translator.prepare_to_benchmark()
    benchmark_set = load_benchmark_set(max_samples=SMOKE_NUM_SAMPLES if smoke else None)
    predicted_latents = translate_set(translator, benchmark_set)
    metrics["latent_mse"] = float((predicted_latents - benchmark_set.latents["latents_flux2"].float()).square().mean())
    translator.model = None
    torch.cuda.empty_cache()
    results_directory = research_run_directory(phase_of(run_path), name) / "benchmark"
    with tempfile.TemporaryDirectory() as temporary_directory:
        statistics_directory = Path(temporary_directory) if smoke else STATISTICS_DIRECTORY
        for key, reference in TRANSLATOR_DECODERS.items():
            vae, _ = load_decoder(reference)
            images_directory = None if smoke else results_directory / f"images_{reference}"
            if images_directory is not None and images_directory.exists():
                shutil.rmtree(images_directory)
            metrics[key] = evaluate_quality(
                make_latent_predictor(vae, predicted_latents),
                benchmark_set,
                build_fid_evaluator(benchmark_set, statistics_directory, IMAGE_SIZE),
                IMAGE_SIZE,
                images_directory,
                NUM_SAVED_IMAGES,
            )
            del vae
            torch.cuda.empty_cache()
    metrics["settings"]["num_samples"] = len(benchmark_set)
    if not smoke:
        results_directory.mkdir(parents=True, exist_ok=True)
        (results_directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def benchmark_reference(reference: str, speed: bool, speed_only: bool, smoke: bool) -> None:
    vae, latent_space = load_decoder(reference)
    name = f"reference_{reference}"
    results_directory = BENCHMARK_OUTPUTS_DIRECTORY / SET_NAME / name
    metrics_path = results_directory / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() and not smoke else {}
    metrics["settings"] = {"name": name, "smoke": smoke, "decoder_dtype": str(VAE_DTYPE)}
    if speed or speed_only:
        metrics["speed"] = measure_decoder_speed(vae, latent_space)
    if not speed_only:
        benchmark_set = load_benchmark_set(max_samples=SMOKE_NUM_SAMPLES if smoke else None)
        latents = benchmark_set.latents["latents_h3" if latent_space == "h3" else "latents_flux2"]
        with tempfile.TemporaryDirectory() as temporary_directory:
            statistics_directory = Path(temporary_directory) if smoke else STATISTICS_DIRECTORY
            images_directory = None if smoke else results_directory / "images"
            if images_directory is not None and images_directory.exists():
                shutil.rmtree(images_directory)
            metrics["quality"] = evaluate_quality(
                make_latent_predictor(vae, latents),
                benchmark_set,
                build_fid_evaluator(benchmark_set, statistics_directory, IMAGE_SIZE),
                IMAGE_SIZE,
                images_directory,
                NUM_SAVED_IMAGES,
            )
        metrics["settings"]["num_samples"] = len(benchmark_set)
    if not smoke:
        results_directory.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def main() -> None:
    arguments = parse_arguments()
    if arguments.prepare_cache:
        build_fid_evaluator(load_benchmark_set(), STATISTICS_DIRECTORY, IMAGE_SIZE)
    elif arguments.run is not None:
        benchmark_run(arguments.run, arguments.smoke)
    else:
        benchmark_reference(arguments.reference, arguments.speed, arguments.speed_only, arguments.smoke)


if __name__ == "__main__":
    main()
