"""
Benchmark of one autoresearch_7 run (`src/stdev/ar7/runs/run_<ID>.py`) on its task's Axis-V1 1k set.

- translator: `benchmark_datasets/axis_v1_1k_h3_flux2` (H3 latents in), decoded with the FLUX.2 small decoder
  (autoresearch_6 convention);
- upscaler: `benchmark_datasets/axis_v1_1k_flux2_2x` (FLUX.2 latents of the 512 bilinear downscale in), decoded with
  the full FLUX.2 VAE (autoresearch_3 convention).

Metrics: patch_fid (main), fid, psnr, low_res_mse, chroma_ciede2000 (as before), latent_mse, plus colour glitch
counts against the oracle decode (the same decoder on the ground truth latents): Lab of 16 px means, Euclidean
distance per 16 px token; `glitch_tokens_de6_per_mp` / `glitch_tokens_de10_per_mp` count tokens above 6 / 10 per
megapixel (`reports/h3_translator_residual_distributions.md`). Speed: batch 1 `single_forward` (base + one network
pass = a 1-step student) at 1024 output, compiled latency and eager peak VRAM.

Writes `raw_results/ar7/<run>/metrics.json`, `token_errors.pt` ([N, 64, 64] fp16 dE per token), 32 images.

    python scripts/run_ar7_benchmark.py run_0000 [--smoke] [--no-speed]
    python scripts/run_ar7_benchmark.py --prepare-cache    # FID statistics and oracle colours of both tasks
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from tqdm import tqdm

from stdev.ar7.core import SOURCE_CHANNELS, Predictor, load_run_config
from stdev.flux_benchmark import benchmark as flux_benchmark
from stdev.h3_benchmark import benchmark as h3_benchmark
from stdev.upscale_benchmark.metrics import rgb_to_lab, roundtrip_errors
from stdev.vaes.flux_2_vae import Flux2VAE

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIRECTORY = REPOSITORY_ROOT / "raw_results" / "ar7"
ORACLE_CACHE_DIRECTORY = REPOSITORY_ROOT / "benchmark_cache" / "ar7"
TASKS = {
    "translator": {
        "dataset_directory": REPOSITORY_ROOT / "benchmark_datasets" / "axis_v1_1k_h3_flux2",
        "statistics_directory": REPOSITORY_ROOT / "benchmark_cache" / "axis_v1_1k_h3_flux2",
        "decoder_path": REPOSITORY_ROOT / "models" / "FLUX.2-small-decoder",
    },
    "upscaler": {
        "dataset_directory": REPOSITORY_ROOT / "benchmark_datasets" / "axis_v1_1k_flux2_2x",
        "statistics_directory": REPOSITORY_ROOT / "benchmark_cache" / "axis_v1_1k_flux2_2x",
        "decoder_path": REPOSITORY_ROOT / "models" / "FLUX.2-klein-4B" / "vae",
    },
}
VAE_DTYPE = torch.bfloat16
PREDICT_BATCH_SIZE = 8
DECODE_BATCH_SIZE = 4
QUALITY_BATCH_SIZE = 8
TOKEN_PIXELS = 16
NUM_SAVED_IMAGES = 32
SMOKE_NUM_SAMPLES = 16
WARMUP_ITERATIONS = 10
LATENCY_ITERATIONS = 50
GLITCH_THRESHOLDS = (6.0, 10.0)
BYTES_PER_MEGABYTE = 2**20


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name", nargs="?")
    parser.add_argument("--prepare-cache", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-speed", action="store_true")
    return parser.parse_args()


class TaskData:
    """
    Benchmark dataset of a task: sources [N, C, 64, 64], targets [N, 32, 128, 128], ground truth / low resolution
    image directories and the FID evaluator builder.
    """

    def __init__(self, task: str, max_samples: int | None) -> None:
        settings = TASKS[task]
        self.task = task
        self.statistics_directory = settings["statistics_directory"]
        self.decoder_path = settings["decoder_path"]
        if task == "translator":
            self.dataset = h3_benchmark.H3BenchmarkDataset(settings["dataset_directory"], max_samples)
            self.sources = self.dataset.latents_h3
            self.targets = self.dataset.latents_flux2
            self.build_fid_evaluator = h3_benchmark.build_fid_evaluator
        else:
            self.dataset = flux_benchmark.FluxBenchmarkDataset(settings["dataset_directory"], max_samples)
            self.sources = self.dataset.latents
            self.targets = self.dataset.latents_high
            self.build_fid_evaluator = flux_benchmark.build_fid_evaluator
        self.sample_names = self.dataset.sample_names

    def __len__(self) -> int:
        return len(self.sample_names)

    def load_pixels(self, directory: Path, names: list[str]) -> torch.Tensor:
        """
        returns:
            pixels: [B, 3, H, W], channel_order: RGB, pixel_values: [0...1], dtype: torch.float32, on cuda
        """
        return h3_benchmark.H3BenchmarkDataset.load_pixels(self.dataset, directory, names)


def load_decoder(data: TaskData) -> Flux2VAE:
    return Flux2VAE(str(data.decoder_path), device="cuda", dtype=VAE_DTYPE)


@torch.no_grad()
def decode(decoder: Flux2VAE, latents: torch.Tensor) -> torch.Tensor:
    """
    args:
        latents: [B, 32, 128, 128] normalized FLUX.2 latents
    returns:
        pixels: [B, 3, 1024, 1024], pixel_values: [0...1] quantized to 8 bit, dtype: torch.float32
    """
    pixels = torch.cat(
        [
            decoder.decode(latents[start : start + DECODE_BATCH_SIZE].cuda().float().unsqueeze(2))
            for start in range(0, latents.shape[0], DECODE_BATCH_SIZE)
        ]
    )
    return pixels.clamp(0, 1).mul(255).round().div(255)


def pooled_lab(pixels: torch.Tensor) -> torch.Tensor:
    """
    args:
        pixels: [B, 3, H, W], pixel_values: [0...1]
    returns:
        lab: [B, 3, H / 16, W / 16], Lab of 16 px mean colours, dtype: torch.float32
    """
    return functional.avg_pool2d(rgb_to_lab(pixels.double()), TOKEN_PIXELS).float()


def oracle_lab_path(task: str, num_samples: int) -> Path:
    return ORACLE_CACHE_DIRECTORY / f"{task}_oracle_lab16_{num_samples}.pt"


@torch.no_grad()
def oracle_lab(data: TaskData, decoder: Flux2VAE) -> torch.Tensor:
    """
    returns:
        lab: [N, 3, 64, 64] pooled Lab of the oracle decode (cached per task and sample count)
    """
    path = oracle_lab_path(data.task, len(data))
    if path.exists():
        return torch.load(path)
    values = [
        pooled_lab(decode(decoder, data.targets[start : start + QUALITY_BATCH_SIZE])).cpu()
        for start in tqdm(range(0, len(data), QUALITY_BATCH_SIZE), desc=f"oracle colours {data.task}")
    ]
    result = torch.cat(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)
    return result


def save_image(pixels: torch.Tensor, path: Path) -> None:
    h3_benchmark.save_image(pixels, path)


@torch.no_grad()
def measure_speed(predictor: Predictor, source_channels: int) -> dict[str, float]:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline_bytes = torch.cuda.memory_allocated()
    predictor.prepare_to_benchmark()
    torch.cuda.synchronize()
    weights_bytes = torch.cuda.memory_allocated() - baseline_bytes
    latents = torch.randn(1, source_channels, 64, 64, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        predictor.single_forward(latents)
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated() - baseline_bytes
    predictor.compile()
    latency = h3_benchmark.measure_latency(lambda: predictor.single_forward(latents), WARMUP_ITERATIONS, LATENCY_ITERATIONS)
    predictor.uncompile()
    return {
        "latency_ms_p95": latency["p95"],
        "latency_ms_mean": latency["mean"],
        "peak_vram_mb": peak_bytes / BYTES_PER_MEGABYTE,
        "weights_vram_mb": weights_bytes / BYTES_PER_MEGABYTE,
    }


@torch.no_grad()
def predict_all(predictor: Predictor, data: TaskData) -> torch.Tensor:
    """
    returns:
        latents: [N, 32, 128, 128], dtype: torch.float32, on cpu
    """
    predictions = []
    for start in tqdm(range(0, len(data), PREDICT_BATCH_SIZE), desc="Predict"):
        latents_source = data.sources[start : start + PREDICT_BATCH_SIZE].cuda().float()
        predictions.append(predictor.predict(latents_source).float().cpu())
    return torch.cat(predictions)


@torch.no_grad()
def evaluate(data: TaskData, predictions: torch.Tensor, statistics_directory: Path, images_directory: Path | None) -> tuple[dict, torch.Tensor]:
    """
    returns:
        quality metrics, token errors [N, 64, 64] (16 px Lab distance to the oracle decode), dtype: torch.float16
    """
    decoder = load_decoder(data)
    reference_lab = oracle_lab(data, decoder)
    fid_evaluator = data.build_fid_evaluator(data.dataset, statistics_directory)
    if images_directory is not None:
        images_directory.mkdir(parents=True, exist_ok=True)
    psnr_values, mse_values, color_values, token_errors = [], [], [], []
    for start in tqdm(range(0, len(data), QUALITY_BATCH_SIZE), desc="Quality"):
        indices = list(range(start, min(start + QUALITY_BATCH_SIZE, len(data))))
        names = [data.sample_names[index] for index in indices]
        pixels = decode(decoder, predictions[indices])
        fid_evaluator.update(pixels)
        ground_truth = data.load_pixels(data.dataset.ground_truth_directory, names)
        full_mse = (pixels.double() - ground_truth.double()).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnr_values.extend((10 * torch.log10(1.0 / full_mse)).tolist())
        mse, color_difference = roundtrip_errors(pixels, data.load_pixels(data.dataset.low_resolution_directory, names))
        mse_values.extend(mse.tolist())
        color_values.extend(color_difference.tolist())
        token_errors.append((pooled_lab(pixels).cpu() - reference_lab[indices]).norm(dim=1).half())
        if images_directory is not None:
            for offset, index in enumerate(indices):
                if index < NUM_SAVED_IMAGES:
                    save_image(pixels[offset], images_directory / f"{data.sample_names[index]}.png")
    quality = fid_evaluator.compute()
    quality["psnr"] = float(np.mean(psnr_values))
    quality["low_res_mse"] = float(np.mean(mse_values))
    quality["chroma_ciede2000"] = float(np.mean(color_values))
    errors = torch.cat(token_errors)  # [N, 64, 64]
    megapixels = errors.numel() * TOKEN_PIXELS**2 / 1e6
    quality["mean_token_de"] = float(errors.float().mean())
    for threshold in GLITCH_THRESHOLDS:
        quality[f"glitch_tokens_de{threshold:.0f}_per_mp"] = float((errors.float() > threshold).sum()) / megapixels
    return quality, errors


def prepare_cache() -> None:
    for task in TASKS:
        data = TaskData(task, None)
        data.build_fid_evaluator(data.dataset, data.statistics_directory)
        oracle_lab(data, load_decoder(data))
        torch.cuda.empty_cache()


def main() -> None:
    arguments = parse_arguments()
    if arguments.prepare_cache:
        prepare_cache()
        return
    config = load_run_config(arguments.run_name)
    data = TaskData(config.task, SMOKE_NUM_SAMPLES if arguments.smoke else None)
    predictor = Predictor(arguments.run_name)
    metrics: dict = {"settings": {"name": config.run_name, "task": config.task, "smoke": arguments.smoke}}
    if not arguments.no_speed:
        metrics["speed"] = measure_speed(predictor, SOURCE_CHANNELS[config.task])
        print(json.dumps(metrics["speed"]), flush=True)
    else:
        predictor.prepare_to_benchmark()
    predictions = predict_all(predictor, data)
    metrics["latent_mse"] = float((predictions - data.targets.float()).square().mean())
    predictor.model = None
    predictor.network = None
    torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory() as temporary_directory:
        results_directory = Path(temporary_directory) if arguments.smoke else RESULTS_DIRECTORY / config.run_name
        statistics_directory = Path(temporary_directory) / "statistics" if arguments.smoke else data.statistics_directory
        images_directory = results_directory / "images"
        if images_directory.exists():
            shutil.rmtree(images_directory)
        metrics["quality"], token_errors = evaluate(data, predictions, statistics_directory, images_directory)
        metrics["settings"]["num_samples"] = len(data)
        results_directory.mkdir(parents=True, exist_ok=True)
        (results_directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
        torch.save(token_errors, results_directory / "token_errors.pt")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
