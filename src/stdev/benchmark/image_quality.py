"""
Quality of predicted images on a fixed benchmark set: patch FID (native 256 px tiles, main metric), FID (whole image,
Inception 299), PSNR against the ground truth, and roundtrip consistency (prediction downscaled 2x vs the low
resolution input: MSE and chroma CIEDE2000).

A benchmark set directory holds `ground_truth/<name>.png`, `low_resolution/<name>.png` (bilinear 2x downscale of the
ground truth), `manifest.json` (`sample_names`) and latent tensors `<key>.pt` ([N, ...], one row per sample).
"""

import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from tqdm import tqdm

from stdev.benchmark.fid import FIDEvaluator, FIDReference
from stdev.benchmark.metrics import roundtrip_errors

FID_PATCH_SIZE = 256
QUALITY_BATCH_SIZE = 8
FID_BATCH_SIZE = 16


class ImageBenchmarkSet:
    def __init__(self, dataset_directory: Path, latent_keys: tuple[str, ...], max_samples: int | None = None) -> None:
        manifest = json.loads((dataset_directory / "manifest.json").read_text())
        self.dataset_directory = dataset_directory
        self.ground_truth_directory = dataset_directory / "ground_truth"
        self.low_resolution_directory = dataset_directory / "low_resolution"
        self.sample_names: list[str] = manifest["sample_names"][:max_samples]
        self.latents: dict[str, torch.Tensor] = {
            key: torch.load(dataset_directory / f"{key}.pt")[: len(self.sample_names)] for key in latent_keys
        }

    def __len__(self) -> int:
        return len(self.sample_names)

    def load_pixels(self, directory: Path, names: list[str]) -> torch.Tensor:
        """
        returns:
            pixels: [B, 3, H, W], channel_order: RGB, pixel_values: [0...1], dtype: torch.float32, on cuda
        """
        images = np.stack(
            [cv2.cvtColor(cv2.imread(str(directory / f"{name}.png")), cv2.COLOR_BGR2RGB) for name in names]
        )
        return torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255.0


def build_fid_evaluator(benchmark_set: ImageBenchmarkSet, statistics_directory: Path, image_size: int) -> FIDEvaluator:
    """
    Ground truth statistics are cached in `statistics_directory` per number of samples.
    """
    common_arguments = {
        "image_dir": str(benchmark_set.ground_truth_directory),
        "file_names": [f"{name}.png" for name in benchmark_set.sample_names],
    }
    count = len(benchmark_set)
    return FIDEvaluator(
        references=[
            FIDReference(
                name="fid", stats_path=str(statistics_directory / f"fid_stats_{count}.pt"), **common_arguments
            ),
            FIDReference(
                name="patch_fid",
                stats_path=str(statistics_directory / f"patch_fid_stats_{count}.pt"),
                patch_size=FID_PATCH_SIZE,
                **common_arguments,
            ),
        ],
        image_size=image_size,
        batch_size=FID_BATCH_SIZE,
    )


def save_image(pixels: torch.Tensor, path: Path) -> None:
    """
    Write an RGB example and report failures even when the image library returns a false flag.

    args:
        pixels: [3, H, W], channel_order: RGB, pixel_values: [0...1]
    """
    image = pixels.clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write benchmark example {path}")


@torch.no_grad()
def evaluate_quality(
    predict_pixels: Callable[[torch.Tensor], torch.Tensor],
    benchmark_set: ImageBenchmarkSet,
    fid_evaluator: FIDEvaluator,
    image_size: int,
    samples_directory: Path | None,
    num_saved_samples: int,
) -> dict[str, float]:
    """
    args:
        predict_pixels: sample indices [B] -> pixels [B, 3, image_size, image_size], pixel_values: [0...1]
    returns:
        fid, patch_fid, psnr, low_res_mse, chroma_ciede2000
    """
    if samples_directory is not None:
        samples_directory.mkdir(parents=True, exist_ok=True)
    mse_values: list[float] = []
    color_difference_values: list[float] = []
    psnr_values: list[float] = []
    for start in tqdm(range(0, len(benchmark_set), QUALITY_BATCH_SIZE), desc="Quality"):
        indices = torch.arange(start, min(start + QUALITY_BATCH_SIZE, len(benchmark_set)))
        names = [benchmark_set.sample_names[index] for index in indices]
        pixels = predict_pixels(indices)
        pixels = pixels.clamp(0, 1).mul(255).round().div(255)
        if tuple(pixels.shape[1:]) != (3, image_size, image_size):
            raise ValueError(f"Prediction shape {tuple(pixels.shape)}")
        fid_evaluator.update(pixels)
        ground_truth = benchmark_set.load_pixels(benchmark_set.ground_truth_directory, names)
        full_mse = (pixels.double() - ground_truth.double()).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnr_values.extend((10 * torch.log10(1.0 / full_mse)).tolist())
        low_resolution = benchmark_set.load_pixels(benchmark_set.low_resolution_directory, names)
        mse, color_difference = roundtrip_errors(pixels, low_resolution)
        mse_values.extend(mse.tolist())
        color_difference_values.extend(color_difference.tolist())
        if samples_directory is not None:
            for offset, index in enumerate(indices.tolist()):
                if index < num_saved_samples:
                    save_image(pixels[offset], samples_directory / f"{benchmark_set.sample_names[index]}.png")
    quality = fid_evaluator.compute()
    quality["psnr"] = float(np.mean(psnr_values))
    quality["low_res_mse"] = float(np.mean(mse_values))
    quality["chroma_ciede2000"] = float(np.mean(color_difference_values))
    return quality
