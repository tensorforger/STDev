"""
Benchmark of H3-Image -> FLUX.2 latent translators (ar06) on the fixed Axis-V1 1k set `axis_v1_1k_h3_flux2`
(`latents_h3.pt` [N, 24, 64, 64], `latents_flux2.pt` [N, 32, 128, 128], 1024 px images; built by
`scripts/data/encode_h3_datasets.py`). Predicted FLUX.2 latents are decoded with the FLUX.2 small decoder (main) and
TAEF2; reference rows decode ground truth latents with the native decoders.
"""

from typing import Callable, Protocol

import torch
from tqdm import tqdm

from stdev.benchmark.image_quality import ImageBenchmarkSet
from stdev.benchmark.profiling import BYTES_PER_MEGABYTE, measure_latency, measure_peak_memory
from stdev.paths import BENCHMARK_CACHE_DIRECTORY, BENCHMARK_DATA_DIRECTORY, MODELS_DIRECTORY
from stdev.vaes.vae import VAE

SET_NAME = "axis_v1_1k_h3_flux2"
DATASET_DIRECTORY = BENCHMARK_DATA_DIRECTORY / SET_NAME
STATISTICS_DIRECTORY = BENCHMARK_CACHE_DIRECTORY / SET_NAME
LATENT_KEYS = ("latents_h3", "latents_flux2")
IMAGE_SIZE = 1024
H3_LATENT_CHANNELS = 24
FLUX2_LATENT_CHANNELS = 32
SPEED_RESOLUTIONS = (1024, 2048, 4096)
VAE_DTYPE = torch.bfloat16
REFERENCES = ("h3", "h3_untiled", "ostris", "flux2", "flux2_small", "taef2")
TRANSLATOR_DECODERS = {"quality": "flux2_small", "quality_taef2": "taef2"}
DECODE_BATCH_SIZE = 4
TRANSLATE_BATCH_SIZE = 8
WARMUP_ITERATIONS = 3
LATENCY_ITERATIONS = 10
TRANSLATOR_WARMUP_ITERATIONS = 5
TRANSLATOR_LATENCY_ITERATIONS = 20


class Translator(Protocol):
    def prepare_to_benchmark(self) -> None: ...
    def compile(self) -> None: ...
    def translate(self, latents: torch.Tensor) -> torch.Tensor: ...
    def single_forward(self, latents: torch.Tensor) -> torch.Tensor: ...


def load_benchmark_set(max_samples: int | None = None) -> ImageBenchmarkSet:
    return ImageBenchmarkSet(DATASET_DIRECTORY, LATENT_KEYS, max_samples)


def load_decoder(reference: str) -> tuple[VAE, str]:
    """
    returns:
        VAE wrapper and the latent space it decodes ("h3" or "flux2")
    """
    from stdev.vaes.flux_2_vae import Flux2VAE
    from stdev.vaes.minimax_h3_image_vae import MiniMaxH3ImageVAE
    from stdev.vaes.tiny_flux_2_vae import TinyFlux2VAE

    if reference in ("h3", "h3_untiled"):
        path = MODELS_DIRECTORY / "MiniMax-H3-Image" / "vae_diffusers"
        return MiniMaxH3ImageVAE(str(path), dtype=VAE_DTYPE, use_tiling=reference == "h3"), "h3"
    if reference == "ostris":
        return MiniMaxH3ImageVAE(str(MODELS_DIRECTORY / "ostris_h3_image_vae"), dtype=VAE_DTYPE), "h3"
    if reference == "flux2":
        return Flux2VAE(str(MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae"), dtype=VAE_DTYPE), "flux2"
    if reference == "flux2_small":
        return Flux2VAE(str(MODELS_DIRECTORY / "FLUX.2-small-decoder"), dtype=VAE_DTYPE), "flux2"
    if reference == "taef2":
        return TinyFlux2VAE(str(MODELS_DIRECTORY / "taef2" / "taef2.safetensors"), dtype=VAE_DTYPE), "flux2"
    raise ValueError(reference)


def decoder_only_bytes(vae: VAE) -> int:
    decoder = getattr(vae.model, "decoder")
    modules = [decoder] + [getattr(vae.model, name) for name in ("post_quant_conv",) if hasattr(vae.model, name)]
    return sum(parameter.numel() * parameter.element_size() for module in modules for parameter in module.parameters())


def measure_decoder_speed(vae: VAE, latent_space: str) -> dict[str, dict[str, float | str]]:
    """
    Decode of random normalized latents at every SPEED_RESOLUTIONS size, batch 1, eager.
    """
    channels, compression = (H3_LATENT_CHANNELS, 16) if latent_space == "h3" else (FLUX2_LATENT_CHANNELS, 8)
    decoder_megabytes = decoder_only_bytes(vae) / BYTES_PER_MEGABYTE
    results: dict[str, dict[str, float | str]] = {}
    for resolution in SPEED_RESOLUTIONS:
        size = resolution // compression
        latents = torch.randn(1, channels, 1, size, size, device="cuda")

        def decode() -> torch.Tensor:
            return vae.decode(latents)

        try:
            activation_megabytes = measure_peak_memory(decode)
            latency = measure_latency(decode, WARMUP_ITERATIONS, LATENCY_ITERATIONS)
            results[str(resolution)] = {
                "latency_ms_mean": latency["mean"],
                "latency_ms_p95": latency["p95"],
                "peak_vram_mb": decoder_megabytes + activation_megabytes,
                "decoder_weights_mb": decoder_megabytes,
            }
        except torch.OutOfMemoryError:
            results[str(resolution)] = {"error": "out of memory"}
        torch.cuda.empty_cache()
        print(resolution, results[str(resolution)], flush=True)
    return results


def make_latent_predictor(vae: VAE, latents: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    args:
        latents: [N, C, h, w], normalized latents of the decoder's space, one row per benchmark sample
    returns:
        predict: sample indices [B] -> pixels [B, 3, H, W], channel_order: RGB, pixel_values: [0...1]
    """

    def predict(indices: torch.Tensor) -> torch.Tensor:
        batch = latents[indices].cuda().float()
        return torch.cat(
            [
                vae.decode(batch[start : start + DECODE_BATCH_SIZE].unsqueeze(2))
                for start in range(0, batch.shape[0], DECODE_BATCH_SIZE)
            ]
        )

    return predict


@torch.no_grad()
def measure_translator_speed(translator: Translator, smoke: bool) -> dict[str, dict[str, float | str]]:
    """
    Eager peak VRAM (weights + activations) of one `single_forward` per resolution, then compiled latency.
    The weights must not be loaded yet: memory is counted from the level before `prepare_to_benchmark`.
    """
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline_bytes = torch.cuda.memory_allocated()
    translator.prepare_to_benchmark()
    torch.cuda.synchronize()
    weights_megabytes = (torch.cuda.memory_allocated() - baseline_bytes) / BYTES_PER_MEGABYTE
    resolutions = SPEED_RESOLUTIONS[:1] if smoke else SPEED_RESOLUTIONS
    results: dict[str, dict[str, float | str]] = {}
    inputs = {}
    for resolution in resolutions:
        inputs[resolution] = torch.randn(1, H3_LATENT_CHANNELS, resolution // 16, resolution // 16, device="cuda")
        try:
            activation_megabytes = measure_peak_memory(lambda: translator.single_forward(inputs[resolution]))
            results[str(resolution)] = {
                "peak_vram_mb": weights_megabytes + activation_megabytes,
                "weights_mb": weights_megabytes,
            }
        except torch.OutOfMemoryError:
            results[str(resolution)] = {"error": "out of memory"}
        torch.cuda.empty_cache()
    if not smoke:
        translator.compile()
    for resolution in resolutions:
        if "error" in results[str(resolution)]:
            continue
        latency = measure_latency(
            lambda: translator.single_forward(inputs[resolution]),
            1 if smoke else TRANSLATOR_WARMUP_ITERATIONS,
            2 if smoke else TRANSLATOR_LATENCY_ITERATIONS,
        )
        results[str(resolution)].update({"latency_ms_mean": latency["mean"], "latency_ms_p95": latency["p95"]})
        print(resolution, results[str(resolution)], flush=True)
    if not smoke:
        torch._dynamo.reset()
    return results


@torch.no_grad()
def translate_set(translator: Translator, benchmark_set: ImageBenchmarkSet) -> torch.Tensor:
    """
    returns:
        latents: [N, 32, 128, 128], predicted normalized FLUX.2 latents, dtype: torch.float32, on cpu
    """
    source_latents = benchmark_set.latents["latents_h3"]
    predictions = []
    for start in tqdm(range(0, len(benchmark_set), TRANSLATE_BATCH_SIZE), desc="Translate"):
        latents = source_latents[start : start + TRANSLATE_BATCH_SIZE].cuda().float()
        predicted = translator.translate(latents).float()
        expected_shape = (latents.shape[0], FLUX2_LATENT_CHANNELS, 2 * latents.shape[2], 2 * latents.shape[3])
        if tuple(predicted.shape) != expected_shape:
            raise ValueError(f"translate returned {tuple(predicted.shape)}, expected {expected_shape}")
        predictions.append(predicted.cpu())
    return torch.cat(predictions)
