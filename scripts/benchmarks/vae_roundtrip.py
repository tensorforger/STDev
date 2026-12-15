"""
VAE roundtrip quality on the 1024 px ground truth images of the Axis-V1 1k benchmark (`axis_v1_1k_flux2_2x`):
encode -> decode, bf16 weights, deterministic latents (posterior mode / mean), no latent upscaling, no HFF. For FLUX.2
this equals the `oracle` row of the upscaler benchmarks. Every image VAE of `stdev.vaes` has a row in `VAES`; RGBA VAEs
get an opaque alpha channel of ones and are scored on RGB.

Metrics against the ground truth: patch_fid (native 256 px tiles, main), fid, psnr, mse, ciede2000 (mean over pixels),
lpips (AlexNet, full 1024² image), color_shift (CIEDE2000 between 32×32 px block means: low-frequency tone and colour
error, insensitive to lost detail).
`--speed` adds batch 1 encode / decode latency, peak VRAM above the weights and the weight size at 1024 px (eager, as
each wrapper ships: e.g. the H3 decoder runs the released 256 px diffusers tiling).
Results: `<results directory>/<vae>/{metrics,per_image}.json` and the first images in `images/`.

Run:
    python scripts/benchmarks/vae_roundtrip.py --vae flux2 --speed
    python scripts/benchmarks/vae_roundtrip.py --vae all --speed --results-directory <directory> (skips finished rows)
    python scripts/benchmarks/vae_roundtrip.py --vae kvae_image_3_0 --speed [--smoke]
    python scripts/benchmarks/vae_roundtrip.py --vae flux2 --decoder-file <ComfyUI / diffusers VAE file> --name <row>
        (FLUX.2 encoder, decoder and latent statistics from the file, e.g. flux2-vae_small.safetensors)
"""

import argparse
import gc
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from diffusers.models import AutoencoderKLFlux2
from safetensors.torch import load_file
from torchmetrics.functional.image.lpips import _LPIPS
from tqdm import tqdm

from stdev.benchmark.fid import FIDEvaluator, FIDReference
from stdev.benchmark.image_quality import FID_PATCH_SIZE, save_image
from stdev.benchmark.latent_upscale import OUTPUT_PIXEL_SIZE
from stdev.benchmark.metrics import ciede2000, rgb_to_lab
from stdev.benchmark.profiling import BYTES_PER_MEGABYTE, measure_latency, measure_peak_memory
from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    EXPORTS_DIRECTORY,
    MODELS_DIRECTORY,
)
from stdev.vaes.vae import VAE

DATASET_DIRECTORY = BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_flux2_2x"
STATISTICS_DIRECTORY = BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x"
RESULTS_DIRECTORY = BENCHMARK_OUTPUTS_DIRECTORY / "vae_roundtrip_axis_v1_1k"
VAE_DTYPE = torch.bfloat16
BATCH_SIZE = 4
SMOKE_NUM_SAMPLES = 16
NUM_SAVED_IMAGES = 32
WARMUP_ITERATIONS = 3
LATENCY_ITERATIONS = 10
COLOR_SHIFT_BLOCK = 32
LPIPS_BATCH_SIZE = 2


@dataclass(frozen=True)
class VAEEntry:
    """label: name in tables and plots; family: plot group; batch_size: roundtrip batch (memory heavy VAEs use less)"""

    label: str
    family: str
    load: Callable[[], VAE]
    batch_size: int = BATCH_SIZE


class OpaqueRGBAVAE(VAE):
    """RGB view of an RGBA VAE: encodes the image with an opaque alpha channel of ones, returns the decoded RGB."""

    def __init__(self, vae: VAE) -> None:
        super().__init__(
            pixel_channels=3,
            latent_channels=vae.latent_channels,
            spatial_compression=vae.spatial_compression,
            temporal_compression=1,
            is_video=False,
            size_multiple=vae.size_multiple,
        )
        self.NAME = vae.NAME
        self.rgba = vae

    def _encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        args:
            pixels: [B, 3, 1, H, W], pixel_values: [0...1]
        returns:
            latents: [B, C_latent, 1, h, w], normalized
        """
        opaque = torch.cat((pixels[:, :, 0], torch.ones_like(pixels[:, :1, 0])), dim=1)
        return self.rgba.encode(opaque)

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        """
        returns:
            pixels: [B, 3, 1, H, W], pixel_values: [0...1], not clamped
        """
        return self.rgba.decode(latents)[:, :3].unsqueeze(2)


def load_flux2_file(path: Path) -> VAE:
    """FLUX.2 VAE from a single file in diffusers layout (ComfyUI VAE file); decoder widths from the weights."""
    from stdev.vaes.flux_2_vae import Flux2VAE

    state = load_file(str(path))
    vae = Flux2VAE(str(MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae"), dtype=VAE_DTYPE)
    width = state["decoder.conv_in.weight"].shape[0] // 4
    model = AutoencoderKLFlux2.from_config(vae.model.config, decoder_block_out_channels=(width, 2 * width, 4 * width, 4 * width))
    model.load_state_dict(state)
    vae.model = model.to("cuda", VAE_DTYPE).eval()
    vae.mean.copy_(model.bn.running_mean.view(1, -1, 1, 1).float())
    vae.std.copy_(torch.sqrt(model.bn.running_var.view(1, -1, 1, 1).float() + model.config.batch_norm_eps))
    return vae


def load_steppe(preset: str) -> VAE:
    from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

    files = {
        "teacher": "steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors",
        "wit": "steppe_rgba_vae_wit_v1_bf16.safetensors",
        "preview": "steppe_rgba_vae_preview_v1_bf16.safetensors",
    }
    return OpaqueRGBAVAE(SteppeRGBAVAE(EXPORTS_DIRECTORY / files[preset], dtype=VAE_DTYPE))


def load_flux2(path: Path) -> VAE:
    from stdev.vaes.flux_2_vae import Flux2VAE

    return Flux2VAE(str(path), dtype=VAE_DTYPE)


def load_taef2() -> VAE:
    from stdev.vaes.tiny_flux_2_vae import TinyFlux2VAE

    return TinyFlux2VAE(str(MODELS_DIRECTORY / "taef2" / "taef2.safetensors"), dtype=VAE_DTYPE)


def load_kvae() -> VAE:
    from stdev.vaes.kvae_image_3_0_vae import KVAEImage30VAE

    return KVAEImage30VAE(str(MODELS_DIRECTORY / "KVAE-2D-3.0"), dtype=VAE_DTYPE)


def load_flux1() -> VAE:
    from stdev.vaes.flux_1_vae import Flux1VAE

    return Flux1VAE(str(MODELS_DIRECTORY / "FLUX.1-schnell" / "vae"), dtype=VAE_DTYPE)


def load_sd35() -> VAE:
    from stdev.vaes.sd_3_5_vae import SD35VAE

    return SD35VAE(str(MODELS_DIRECTORY / "stable-diffusion-3.5-large" / "vae"), dtype=VAE_DTYPE)


def load_sdxl() -> VAE:
    from stdev.vaes.sdxl_vae import SDXLVAE

    return SDXLVAE(str(MODELS_DIRECTORY / "sdxl-vae"), dtype=VAE_DTYPE)


def load_wan() -> VAE:
    from stdev.vaes.wan_2_1_vae import Wan21VAE

    return Wan21VAE(str(MODELS_DIRECTORY / "Wan2.1-T2V-1.3B-Diffusers" / "vae"), dtype=VAE_DTYPE, as_image=True)


def load_ming() -> VAE:
    from stdev.vaes.ming_image_vae import MingImageVAE

    return OpaqueRGBAVAE(MingImageVAE(str(MODELS_DIRECTORY / "Ming-Image-0.2-Design" / "vae"), dtype=VAE_DTYPE))


def load_qwen(path: Path) -> VAE:
    from stdev.vaes.qwen_image_2_1_vae import QwenImage21VAE

    return OpaqueRGBAVAE(QwenImage21VAE(str(path), dtype=VAE_DTYPE))


def load_h3() -> VAE:
    from stdev.vaes.minimax_h3_image_vae import MiniMaxH3ImageVAE

    return MiniMaxH3ImageVAE(str(MODELS_DIRECTORY / "MiniMax-H3-Image" / "vae_diffusers"), dtype=VAE_DTYPE)


VAES: dict[str, VAEEntry] = {
    "steppe_teacher": VAEEntry("AyVAE high (teacher)", "AyVAE", lambda: load_steppe("teacher")),
    "steppe_wit": VAEEntry("AyVAE medium (WiT)", "AyVAE", lambda: load_steppe("wit")),
    "steppe_preview": VAEEntry("AyVAE low (preview)", "AyVAE", lambda: load_steppe("preview")),
    "flux2": VAEEntry("FLUX.2", "FLUX.2", lambda: load_flux2(MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae")),
    "flux2_small": VAEEntry(
        "FLUX.2 small decoder", "FLUX.2", lambda: load_flux2(MODELS_DIRECTORY / "FLUX.2-small-decoder")
    ),
    "taef2": VAEEntry("FLUX.2 tiny (TAEF2)", "FLUX.2", load_taef2),
    "kvae_image_3_0": VAEEntry("KVAE-2D-3.0", "Other", load_kvae),
    "sd_3_5": VAEEntry("SD 3.5", "Other", load_sd35),
    "flux_1": VAEEntry("FLUX.1", "Other", load_flux1),
    "sdxl": VAEEntry("SDXL", "Other", load_sdxl),
    "ming_image": VAEEntry("Ming-Image 0.2", "Other", load_ming, batch_size=2),
    "wan_2_1": VAEEntry("Wan 2.1", "Other", load_wan),
    "qwen_image_2_1": VAEEntry(
        "Qwen-Image 2.1", "Other", lambda: load_qwen(MODELS_DIRECTORY / "Qwen-Image-2.1" / "vae"), batch_size=1
    ),
    "qwen_image_2_1_texture_fix": VAEEntry(
        "Qwen-Image 2.1 texture-fix",
        "Other",
        lambda: load_qwen(MODELS_DIRECTORY / "texture-fix-vae-for-qwen-image-2.1"),
        batch_size=1,
    ),
    "minimax_h3_image": VAEEntry("MiniMax-H3-Image", "Other", load_h3),
}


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
                cv2.cvtColor(cv2.imread(str(self.ground_truth_directory / f"{name}.png")), cv2.COLOR_BGR2RGB)
                for name in names
            ]
        )
        return torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255.0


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


def color_shift(reconstruction: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    """
    Low-frequency colour error: CIEDE2000 between the 32×32 px block means of both images.

    args:
        reconstruction: [B, 3, H, W], channel_order: RGB, pixel_values: [0...1]
        original: [B, 3, H, W], channel_order: RGB, pixel_values: [0...1]
    returns:
        color_shift: [B], mean CIEDE2000 over blocks
    """
    reconstruction_blocks = functional.avg_pool2d(reconstruction.double(), COLOR_SHIFT_BLOCK)
    original_blocks = functional.avg_pool2d(original.double(), COLOR_SHIFT_BLOCK)
    return ciede2000(rgb_to_lab(reconstruction_blocks), rgb_to_lab(original_blocks)).mean(dim=(1, 2))


@torch.no_grad()
def evaluate_roundtrip(
    vae: VAE,
    ground_truth: GroundTruthSet,
    statistics_directory: Path,
    images_directory: Path | None,
    batch_size: int,
) -> tuple[dict[str, float], dict[str, list[float]]]:
    """
    returns:
        mean metrics (fid, patch_fid, psnr, mse, ciede2000, lpips, color_shift) and the per image values
    """
    fid_evaluator = build_fid_evaluator(ground_truth, statistics_directory)
    perceptual = _LPIPS(net="alex").eval().cuda()
    if images_directory is not None:
        images_directory.mkdir(parents=True, exist_ok=True)
    per_image: dict[str, list[float]] = {"mse": [], "psnr": [], "ciede2000": [], "lpips": [], "color_shift": []}
    for start in tqdm(range(0, len(ground_truth), batch_size), desc="Roundtrip"):
        names = ground_truth.sample_names[start : start + batch_size]
        original = ground_truth.load_pixels(names)
        reconstruction = vae.decode(vae.encode(original).float())
        reconstruction = reconstruction.clamp(0, 1).mul(255).round().div(255)  # same quantization as a saved PNG
        if tuple(reconstruction.shape[1:]) != (3, OUTPUT_PIXEL_SIZE, OUTPUT_PIXEL_SIZE):
            raise ValueError(f"Reconstruction shape {tuple(reconstruction.shape)}")
        fid_evaluator.update(reconstruction)
        mse = (reconstruction.double() - original.double()).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        per_image["mse"].extend(mse.tolist())
        per_image["psnr"].extend((10 * torch.log10(1.0 / mse)).tolist())
        color_difference = ciede2000(rgb_to_lab(reconstruction.double()), rgb_to_lab(original.double()))
        per_image["ciede2000"].extend(color_difference.mean(dim=(1, 2)).tolist())
        per_image["color_shift"].extend(color_shift(reconstruction, original).tolist())
        for first, second in zip(reconstruction.split(LPIPS_BATCH_SIZE), original.split(LPIPS_BATCH_SIZE)):
            per_image["lpips"].extend(perceptual(first, second, normalize=True).flatten().tolist())
        if images_directory is not None:
            for offset, name in enumerate(names):
                if start + offset < NUM_SAVED_IMAGES:
                    save_image(reconstruction[offset], images_directory / f"{name}.png")
    metrics = fid_evaluator.compute()
    metrics.update({key: float(np.mean(values)) for key, values in per_image.items()})
    return metrics, per_image


def measure_speed(vae: VAE) -> dict[str, dict[str, float]]:
    """
    Batch 1, eager, 1024 px. Peak VRAM is the activation peak above the weights; total adds the weights.
    """
    pixels = torch.rand(1, 3, OUTPUT_PIXEL_SIZE, OUTPUT_PIXEL_SIZE, device="cuda")
    latents = vae.encode(pixels)
    weights_megabytes = (
        sum(parameter.numel() * parameter.element_size() for parameter in vae.parameters()) / BYTES_PER_MEGABYTE
    )
    results: dict[str, dict[str, float]] = {"weights_mb": {"all": weights_megabytes}}
    operations: dict[str, Callable[[], torch.Tensor]] = {
        "encode": lambda: vae.encode(pixels),
        "decode": lambda: vae.decode(latents),
    }
    for name, operation in operations.items():
        latency = measure_latency(operation, WARMUP_ITERATIONS, LATENCY_ITERATIONS)
        peak_megabytes = measure_peak_memory(operation)
        results[name] = {
            "latency_ms_mean": latency["mean"],
            "latency_ms_p95": latency["p95"],
            "peak_vram_mb": peak_megabytes,
            "total_vram_mb": weights_megabytes + peak_megabytes,
        }
    return results


def run_one(
    name: str,
    arguments: argparse.Namespace,
    ground_truth: GroundTruthSet,
) -> dict:
    if arguments.vae_names == ["flux2"] and arguments.decoder_file is not None:
        vae, label, batch_size = load_flux2_file(arguments.decoder_file), arguments.name or "flux2", BATCH_SIZE
    else:
        entry = VAES[name]
        vae, label, batch_size = entry.load(), entry.label, entry.batch_size
    results_directory = arguments.results_directory / (arguments.name or name)
    metrics: dict = {
        "settings": {
            "vae": name,
            "label": label,
            "family": VAES[name].family,
            "decoder_file": str(arguments.decoder_file) if arguments.decoder_file else None,
            "dtype": str(VAE_DTYPE),
            "num_samples": len(ground_truth),
            "batch_size": batch_size,
        }
    }
    with tempfile.TemporaryDirectory() as temporary_directory:
        statistics_directory = Path(temporary_directory) if arguments.smoke else STATISTICS_DIRECTORY
        images_directory = None if arguments.smoke else results_directory / "images"
        if images_directory is not None and images_directory.exists():
            shutil.rmtree(images_directory)
        metrics["quality"], per_image = evaluate_roundtrip(
            vae, ground_truth, statistics_directory, images_directory, batch_size
        )
    if arguments.speed:
        metrics["speed"] = measure_speed(vae)
    if not arguments.smoke:
        results_directory.mkdir(parents=True, exist_ok=True)
        (results_directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (results_directory / "per_image.json").write_text(
            json.dumps({"sample_names": ground_truth.sample_names, **per_image})
        )
    print(json.dumps(metrics, indent=2), flush=True)
    del vae
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae", dest="vae_names", nargs="+", choices=(*VAES, "all"), required=True)
    parser.add_argument("--speed", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true", help="re-run rows that already have metrics.json")
    parser.add_argument("--results-directory", type=Path, default=RESULTS_DIRECTORY)
    parser.add_argument("--decoder-file", type=Path, default=None)
    parser.add_argument("--name", default="", help="results row name (default: --vae), single VAE only")
    arguments = parser.parse_args()
    if arguments.vae_names == ["all"]:
        arguments.vae_names = list(VAES)
    if len(arguments.vae_names) > 1 and (arguments.name or arguments.decoder_file):
        parser.error("--name and --decoder-file need a single --vae")
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))

    sample_names = json.loads((DATASET_DIRECTORY / "manifest.json").read_text())["sample_names"]
    if arguments.smoke:
        sample_names = sample_names[:SMOKE_NUM_SAMPLES]
    ground_truth = GroundTruthSet(DATASET_DIRECTORY / "ground_truth", sample_names)
    for name in arguments.vae_names:
        done = (arguments.results_directory / (arguments.name or name) / "metrics.json").exists()
        if done and not arguments.force and not arguments.smoke:
            print(f"{name}: done, skipped", flush=True)
            continue
        print(f"=== {name}", flush=True)
        run_one(name, arguments, ground_truth)


if __name__ == "__main__":
    main()
