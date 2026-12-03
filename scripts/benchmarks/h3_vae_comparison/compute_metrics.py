"""
Stage 2 of the H3 decoder comparison: the metrics of the autoresearch_6 H3 benchmark (src/stdev/benchmark/latent_translation.py,
`evaluate_quality`) over the PNGs written by decode_with_comfy.py: patch_fid (native 256 tiles), fid, psnr against the
1024 ground truth, low_res_mse / chroma_ciede2000 (roundtrip to the 512 bilinear image). Results are merged with
speed.json into outputs/benchmarks/h3_vae_comparison/results.json.

Run with the STDev venv: .venv/bin/python scripts/benchmarks/h3_vae_comparison/compute_metrics.py [--paths h3 ostris]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from stdev.benchmark.fid import FIDEvaluator, FIDReference
from stdev.benchmark.image_quality import FID_PATCH_SIZE, QUALITY_BATCH_SIZE
from stdev.benchmark.latent_translation import IMAGE_SIZE
from stdev.benchmark.metrics import roundtrip_errors

STDEV_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIRECTORY = STDEV_ROOT / "data" / "benchmarks" / "axis_v1_1k_flux2_2x"
RESULTS_DIRECTORY = STDEV_ROOT / "outputs" / "benchmarks" / "h3_vae_comparison"
STATISTICS_DIRECTORY = RESULTS_DIRECTORY / "fid_statistics"
PATHS = ("h3", "ostris", "p_h3", "steppe_1step", "steppe_base")


def load_pixels(directory: Path, names: list[str]) -> torch.Tensor:
    """
    returns:
        pixels: [B, 3, H, W], RGB, values: [0...1], dtype: torch.float32, on cuda
    """
    from PIL import Image

    images = np.stack([np.asarray(Image.open(directory / f"{name}.png").convert("RGB")) for name in names])
    return torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255.0


def build_evaluator(names: list[str]) -> FIDEvaluator:
    common = {"image_dir": str(DATASET_DIRECTORY / "ground_truth"), "file_names": [f"{name}.png" for name in names]}
    return FIDEvaluator(
        references=[
            FIDReference(name="fid", stats_path=str(STATISTICS_DIRECTORY / f"fid_stats_{len(names)}.pt"), **common),
            FIDReference(
                name="patch_fid",
                stats_path=str(STATISTICS_DIRECTORY / f"patch_fid_stats_{len(names)}.pt"),
                patch_size=FID_PATCH_SIZE,
                **common,
            ),
        ],
        image_size=IMAGE_SIZE,
        batch_size=16,
    )


@torch.no_grad()
def evaluate(path_name: str, names: list[str]) -> dict[str, float]:
    evaluator = build_evaluator(names)
    psnr_values, mse_values, color_values = [], [], []
    for start in tqdm(range(0, len(names), QUALITY_BATCH_SIZE), desc=path_name):
        batch = names[start : start + QUALITY_BATCH_SIZE]
        pixels = load_pixels(RESULTS_DIRECTORY / path_name, batch)
        assert tuple(pixels.shape[1:]) == (3, IMAGE_SIZE, IMAGE_SIZE), pixels.shape
        evaluator.update(pixels)
        ground_truth = load_pixels(DATASET_DIRECTORY / "ground_truth", batch)
        full_mse = (pixels.double() - ground_truth.double()).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnr_values.extend((10 * torch.log10(1.0 / full_mse)).tolist())
        mse, color = roundtrip_errors(pixels, load_pixels(DATASET_DIRECTORY / "low_resolution", batch))
        mse_values.extend(mse.tolist())
        color_values.extend(color.tolist())
    quality = evaluator.compute()
    quality["psnr"] = float(np.mean(psnr_values))
    quality["low_res_mse"] = float(np.mean(mse_values))
    quality["chroma_ciede2000"] = float(np.mean(color_values))
    return {key: float(value) for key, value in quality.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", nargs="*", default=list(PATHS))
    arguments = parser.parse_args()
    names = json.loads((DATASET_DIRECTORY / "manifest.json").read_text())["sample_names"]
    results_path = RESULTS_DIRECTORY / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    speed = json.loads((RESULTS_DIRECTORY / "speed.json").read_text())
    for path_name in arguments.paths:
        results[path_name] = {"metrics": evaluate(path_name, names), "speed": speed.get(path_name, {})}
        print(path_name, results[path_name], flush=True)
        results_path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
