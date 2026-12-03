"""
Benchmark of 2x image latent upscalers (512 -> 1024 px) on fixed Axis-V1 1k sets, one suite per VAE. Predictions are
decoded with the suite's decoder and scored by `stdev.benchmark.image_quality`; speed is the batch 1 single model
forward (`single_forward` of the run, compiled) and the end-to-end `upscale` + decode.

Sets are built by `scripts/data/encode_<vae>_datasets.py`: `latents.pt` ([N, C, h, w], low resolution input),
`latents_hr.pt` ([N, C, 2h, 2w], encoded ground truth) plus the image folders of `ImageBenchmarkSet`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as functional

from stdev.benchmark.image_quality import ImageBenchmarkSet
from stdev.paths import BENCHMARK_CACHE_DIRECTORY, BENCHMARK_DATA_DIRECTORY, MODELS_DIRECTORY

OUTPUT_PIXEL_SIZE = 1024
VAE_DTYPE = torch.bfloat16
LATENT_KEYS = ("latents", "latents_hr")
REFERENCES = ("oracle", "pixel_bicubic", "latent_bilinear")


@dataclass(frozen=True)
class LatentUpscaleSuite:
    """
    decoder_paths: decoder name -> weights directory, the first one is the comparable default.
    decode_batch_size: decode chunk size (large VAEs peak at several GB per 1024 image).
    """

    name: str
    set_name: str
    latent_channels: int
    input_latent_size: int
    decoder_paths: dict[str, Path]
    decode_batch_size: int

    @property
    def dataset_directory(self) -> Path:
        return BENCHMARK_DATA_DIRECTORY / self.set_name

    @property
    def statistics_directory(self) -> Path:
        return BENCHMARK_CACHE_DIRECTORY / self.set_name

    @property
    def default_decoder(self) -> str:
        return next(iter(self.decoder_paths))


SUITES = {
    suite.name: suite
    for suite in (
        LatentUpscaleSuite(
            "flux2", "axis_v1_1k_flux2_2x", 32, 64, {"full": MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae"}, 8
        ),
        LatentUpscaleSuite(
            "qwen_image_2_1",
            "axis_v1_1k_qwen_2x",
            64,
            32,
            {
                "texture_fix": MODELS_DIRECTORY / "texture-fix-vae-for-qwen-image-2.1",
                "official": MODELS_DIRECTORY / "Qwen-Image-2.1" / "vae",
            },
            1,
        ),
        LatentUpscaleSuite(
            "ming_image", "axis_v1_1k_ming_2x", 16, 64, {"ming": MODELS_DIRECTORY / "Ming-Image-0.2-Design" / "vae"}, 2
        ),
    )
}


def load_decoder(suite: LatentUpscaleSuite, decoder_name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    returns:
        decode: latents [B, C, h, w] (normalized) -> pixels [B, 3, 8h or 16h, ...], channel_order: RGB,
        pixel_values: [0...1] (not clamped), dtype: torch.float32
    """
    path = str(suite.decoder_paths[decoder_name])
    if suite.name == "flux2":
        from stdev.vaes.flux_2_vae import Flux2VAE

        vae = Flux2VAE(path, device="cuda", dtype=VAE_DTYPE)
    elif suite.name == "qwen_image_2_1":
        from stdev.vaes.qwen_image_2_1_vae import QwenImage21VAE

        vae = QwenImage21VAE(path, device="cuda", dtype=VAE_DTYPE)
    else:
        from stdev.vaes.ming_image_vae import MingImageVAE

        vae = MingImageVAE(path, device="cuda", dtype=VAE_DTYPE)

    def decode(latents: torch.Tensor) -> torch.Tensor:
        chunks = [
            vae.decode(latents[start : start + suite.decode_batch_size].unsqueeze(2))[:, :3].float()
            for start in range(0, latents.shape[0], suite.decode_batch_size)
        ]
        return torch.cat(chunks)

    return decode


def load_benchmark_set(suite: LatentUpscaleSuite, max_samples: int | None = None) -> ImageBenchmarkSet:
    return ImageBenchmarkSet(suite.dataset_directory, LATENT_KEYS, max_samples)


def latent_predictor(
    upscale: Callable[[torch.Tensor], torch.Tensor],
    decode: Callable[[torch.Tensor], torch.Tensor],
    benchmark_set: ImageBenchmarkSet,
    suite: LatentUpscaleSuite,
    latent_errors: list[float],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Upscales the set's input latents, checks the shape, collects the latent MSE to the encoded ground truth, decodes.

    args:
        upscale: latents [B, C, h, w] -> latents [B, C, 2h, 2w]
    """

    def predict(indices: torch.Tensor) -> torch.Tensor:
        latents = benchmark_set.latents["latents"][indices].cuda()
        upscaled = upscale(latents).float()
        expected_shape = (
            latents.shape[0],
            suite.latent_channels,
            2 * suite.input_latent_size,
            2 * suite.input_latent_size,
        )
        if tuple(upscaled.shape) != expected_shape:
            raise ValueError(f"upscale returned {tuple(upscaled.shape)}, expected {expected_shape}")
        target = benchmark_set.latents["latents_hr"][indices].cuda()
        latent_errors.extend((upscaled - target).square().mean(dim=(1, 2, 3)).tolist())
        return decode(upscaled)

    return predict


def reference_predictor(
    reference: str, decode: Callable[[torch.Tensor], torch.Tensor], benchmark_set: ImageBenchmarkSet
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Non-learned references: `oracle` (VAE roundtrip of the ground truth), `pixel_bicubic` (decoded 512 image, bicubic
    2x), `latent_bilinear` (bilinear 2x latents, decoded).
    """

    def predict(indices: torch.Tensor) -> torch.Tensor:
        latents = benchmark_set.latents["latents"][indices].cuda()
        if reference == "oracle":
            return decode(benchmark_set.latents["latents_hr"][indices].cuda())
        if reference == "pixel_bicubic":
            return functional.interpolate(decode(latents), scale_factor=2, mode="bicubic", align_corners=False)
        if reference == "latent_bilinear":
            return decode(functional.interpolate(latents, scale_factor=2, mode="bilinear", align_corners=False))
        raise ValueError(f"Unknown reference {reference}")

    return predict
