"""
VAE roundtrip quality on the 1024 px ground truth images of the Axis-V1 1k benchmark (`axis_v1_1k_flux2_2x`):
encode -> decode, bf16, no latent upscaling. For FLUX.2 this equals the `oracle` row of the upscaler benchmarks.

Metrics against the ground truth: patch_fid (native 256 px tiles, main), fid, psnr, mse, ciede2000 (mean over pixels).
`--speed` adds batch 1 encode / decode latency and peak VRAM (weights excluded) at 1024 px.
Results: `raw_results/vae_roundtrip_axis_v1_1k/<vae>/{metrics,per_image}.json` and the first images in `images/`.

Run:
    python scripts/run_vae_roundtrip_benchmark.py --vae flux2 --speed
    python scripts/run_vae_roundtrip_benchmark.py --vae kvae_image_3_0 --speed [--smoke]
"""

import argparse
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from tqdm import tqdm

from stdev.flux_benchmark.benchmark import (
    BYTES_PER_MEGABYTE,
    FID_PATCH_SIZE,
    OUTPUT_PIXEL_SIZE,
    save_image,
)
from stdev.h3_benchmark.benchmark import measure_latency, measure_peak_memory
from stdev.upscale_benchmark.metrics import ciede2000, rgb_to_lab
from stdev.utils.fid import FIDEvaluator, FIDReference
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.kvae_image_3_0_vae import KVAEImage30VAE
from stdev.vaes.vae import VAE

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIRECTORY = REPOSITORY_ROOT / "benchmark_datasets" / "axis_v1_1k_flux2_2x"
STATISTICS_DIRECTORY = REPOSITORY_ROOT / "benchmark_cache" / "axis_v1_1k_flux2_2x_upscale"
RESULTS_DIRECTORY = REPOSITORY_ROOT / "raw_results" / "vae_roundtrip_axis_v1_1k"
MODELS_DIRECTORY = REPOSITORY_ROOT / "models"
VAE_DTYPE = torch.bfloat16
BATCH_SIZE = 4
SMOKE_NUM_SAMPLES = 16
NUM_SAVED_IMAGES = 32
WARMUP_ITERATIONS = 3
LATENCY_ITERATIONS = 10


@dataclass
class GroundTruthSet:
    ground_truth_directory: Path
    sample_names: list[str]

    def __len__(self) -> int:
        return len(self.sample_names)

    def load_pixels(self, names: list[str]) -> torch.Tensor:
        """
        returns:
            pixels: [B, 3, 1024, 1024], channel_order: RGB, pixel_values: [0...1], dtype: torch.float32, on cuda
        """
        images = np.stack(
            [
                cv2.cvtColor(
                    cv2.imread(str(self.ground_truth_directory / f"{name}.png")), cv2.COLOR_BGR2RGB
                )
                for name in names
            ]
        )
        return torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255.0


def load_vae(name: str) -> VAE:
    if name == "flux2":
        return Flux2VAE(str(MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae"), dtype=VAE_DTYPE)
    if name == "kvae_image_3_0":
        return KVAEImage30VAE(str(MODELS_DIRECTORY / "KVAE-2D-3.0"), dtype=VAE_DTYPE)
    raise ValueError(name)


def build_fid_evaluator(ground_truth: GroundTruthSet, statistics_directory: Path) -> FIDEvaluator:
    common_arguments = {
        "image_dir": str(ground_truth.ground_truth_directory),
        "file_names": [f"{name}.png" for name in ground_truth.sample_names],
    }
    return FIDEvaluator(
        references=[
            FIDReference(
                name="fid",
                stats_path=str(statistics_directory / f"fid_stats_{len(ground_truth)}.pt"),
                **common_arguments,
            ),
            FIDReference(
                name="patch_fid",
                stats_path=str(statistics_directory / f"patch_fid_stats_{len(ground_truth)}.pt"),
                patch_size=FID_PATCH_SIZE,
                **common_arguments,
            ),
        ],
        image_size=OUTPUT_PIXEL_SIZE,
        batch_size=16,
    )


@torch.no_grad()
def evaluate_roundtrip(
    vae: VAE,
    ground_truth: GroundTruthSet,
    statistics_directory: Path,
    images_directory: Path | None,
) -> tuple[dict[str, float], dict[str, list[float]]]:
    """
    returns:
        mean metrics (fid, patch_fid, psnr, mse, ciede2000) and the per image psnr / ciede2000
    """
    fid_evaluator = build_fid_evaluator(ground_truth, statistics_directory)
    if images_directory is not None:
        images_directory.mkdir(parents=True, exist_ok=True)
    per_image: dict[str, list[float]] = {"mse": [], "psnr": [], "ciede2000": []}
    for start in tqdm(range(0, len(ground_truth), BATCH_SIZE), desc="Roundtrip"):
        names = ground_truth.sample_names[start : start + BATCH_SIZE]
        original = ground_truth.load_pixels(names)
        reconstruction = vae.decode(vae.encode(original).float())
        reconstruction = (
            reconstruction.clamp(0, 1).mul(255).round().div(255)
        )  # same quantization as a saved PNG
        if tuple(reconstruction.shape[1:]) != (3, OUTPUT_PIXEL_SIZE, OUTPUT_PIXEL_SIZE):
            raise ValueError(f"Reconstruction shape {tuple(reconstruction.shape)}")
        fid_evaluator.update(reconstruction)
        mse = (
            (reconstruction.double() - original.double())
            .square()
            .mean(dim=(1, 2, 3))
            .clamp_min(1e-12)
        )
        per_image["mse"].extend(mse.tolist())
        per_image["psnr"].extend((10 * torch.log10(1.0 / mse)).tolist())
        color_difference = ciede2000(
            rgb_to_lab(reconstruction.double()), rgb_to_lab(original.double())
        )
        per_image["ciede2000"].extend(color_difference.mean(dim=(1, 2)).tolist())
        if images_directory is not None:
            for offset, name in enumerate(names):
                if start + offset < NUM_SAVED_IMAGES:
                    save_image(reconstruction[offset], images_directory / f"{name}.png")
    metrics = fid_evaluator.compute()
    metrics.update({key: float(np.mean(values)) for key, values in per_image.items()})
    return metrics, per_image


def measure_speed(vae: VAE) -> dict[str, dict[str, float]]:
    """
    Batch 1, eager, 1024 px. Peak VRAM is the activation peak above the weights.
    """
    pixels = torch.rand(1, 3, OUTPUT_PIXEL_SIZE, OUTPUT_PIXEL_SIZE, device="cuda")
    latents = vae.encode(pixels)
    weights_megabytes = (
        sum(parameter.numel() * parameter.element_size() for parameter in vae.parameters())
        / BYTES_PER_MEGABYTE
    )
    results: dict[str, dict[str, float]] = {"weights_mb": {"all": weights_megabytes}}
    operations: dict[str, Callable[[], torch.Tensor]] = {
        "encode": lambda: vae.encode(pixels),
        "decode": lambda: vae.decode(latents),
    }
    for name, operation in operations.items():
        latency = measure_latency(operation, WARMUP_ITERATIONS, LATENCY_ITERATIONS)
        results[name] = {
            "latency_ms_mean": latency["mean"],
            "latency_ms_p95": latency["p95"],
            "peak_vram_mb": measure_peak_memory(operation),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae", choices=("flux2", "kvae_image_3_0"), required=True)
    parser.add_argument("--speed", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()

    sample_names = json.loads((DATASET_DIRECTORY / "manifest.json").read_text())["sample_names"]
    if arguments.smoke:
        sample_names = sample_names[:SMOKE_NUM_SAMPLES]
    ground_truth = GroundTruthSet(DATASET_DIRECTORY / "ground_truth", sample_names)
    vae = load_vae(arguments.vae)
    results_directory = RESULTS_DIRECTORY / arguments.vae
    metrics: dict = {
        "settings": {
            "vae": arguments.vae,
            "dtype": str(VAE_DTYPE),
            "num_samples": len(ground_truth),
        }
    }
    with tempfile.TemporaryDirectory() as temporary_directory:
        statistics_directory = (
            Path(temporary_directory) if arguments.smoke else STATISTICS_DIRECTORY
        )
        images_directory = None if arguments.smoke else results_directory / "images"
        if images_directory is not None and images_directory.exists():
            shutil.rmtree(images_directory)
        metrics["quality"], per_image = evaluate_roundtrip(
            vae, ground_truth, statistics_directory, images_directory
        )
    if arguments.speed:
        metrics["speed"] = measure_speed(vae)
    if not arguments.smoke:
        results_directory.mkdir(parents=True, exist_ok=True)
        (results_directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (results_directory / "per_image.json").write_text(
            json.dumps({"sample_names": ground_truth.sample_names, **per_image})
        )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
