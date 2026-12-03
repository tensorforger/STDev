"""
H3-Image -> FLUX.2 latent translation for ComfyUI: ComfyUI H3-Image latents (24 channels, 16x, mean / std normalized,
single frame) are padded to the window grid and translated by the residual flow translator (multi-step, classifier
free guidance on the high frequency feature) or its single step student into normalized FLUX.2 latents on the 8x grid,
which are 2x2 patchified into ComfyUI FLUX.2 latents of the same grid size as the H3 latent.
"""

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as functional

from stdev.comfy_nodes.flux_2.sampling import patchify_latents
from stdev.pipelines.flux2.model import LATENT_CHANNELS, WINDOW_SIZE, shift_sigmas
from stdev.pipelines.h3_translator.distill.student import (
    H3StudentTransformer,
    translate_single_step,
)
from stdev.pipelines.h3_translator.model import H3_CHANNELS, H3TranslatorTransformer


@dataclass(frozen=True)
class TranslateSettings:
    steps: int
    cfg: float
    hff: float | None
    negative_hff: float | None
    shift: float
    noise_scale: float
    seed: int


@dataclass(frozen=True)
class DistilledTranslateSettings:
    guidance: float
    hff: float | None
    noise_scale: float
    seed: int


def to_image_latents(latents: torch.Tensor) -> torch.Tensor:
    """
    args:
        latents: [B, 24, 1, h, w] or [B, 24, h, w], ComfyUI H3-Image latents
    returns:
        latents: [B, 24, h, w]
    """
    if latents.ndim == 5:
        assert latents.shape[2] == 1, f"expected single frame H3 latents, got {tuple(latents.shape)}"
        latents = latents[:, :, 0]
    assert latents.ndim == 4 and latents.shape[1] == H3_CHANNELS, (
        f"expected H3-Image latents [B, 24, (1,) h, w], got {tuple(latents.shape)}"
    )
    return latents


def pad_to_window_grid(latents: torch.Tensor) -> torch.Tensor:
    """
    Replicate padding (bottom, right) so that the translated 2x latent grid is a multiple of the window size.

    args:
        latents: [B, C, h, w]
    returns:
        latents: [B, C, h_padded, w_padded]
    """
    multiple = WINDOW_SIZE // 2
    pad_height = -latents.shape[2] % multiple
    pad_width = -latents.shape[3] % multiple
    if pad_height == 0 and pad_width == 0:
        return latents
    return functional.pad(latents, (0, pad_width, 0, pad_height), mode="replicate")


def make_noise(latents_source: torch.Tensor, seed: int, noise_scale: float) -> torch.Tensor:
    """
    args:
        latents_source: [1, 24, h, w]
    returns:
        noise: [1, 32, 2h, 2w], gaussian with std noise_scale, on the device of latents_source
    """
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(
        (1, LATENT_CHANNELS, 2 * latents_source.shape[2], 2 * latents_source.shape[3]),
        generator=generator,
    )
    return noise_scale * noise.to(latents_source.device)


def hff_inputs(hff: float | None, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    returns:
        hff: [1], values: [0...1], hff_mask: [1], dtype: torch.bool, False = null embedding
    """
    value = torch.full((1,), 0.0 if hff is None else hff, device=device)
    mask = torch.full((1,), hff is not None, dtype=torch.bool, device=device)
    return value, mask


@torch.no_grad()
def sample_translation(
    model: H3TranslatorTransformer,
    latents_source: torch.Tensor,
    settings: TranslateSettings,
    seed: int,
    on_step: Callable[[], None],
) -> torch.Tensor:
    """
    Euler sampling of the residual flow for one sample; guidance: negative + cfg * (positive - negative).

    args:
        latents_source: [1, 24, h, w], normalized H3 latents, h and w multiples of WINDOW_SIZE / 2
    returns:
        latents: [1, 32, 2h, 2w], normalized FLUX.2 latents, dtype: torch.float32
    """
    device = latents_source.device
    dtype = next(model.parameters()).dtype
    samples = make_noise(latents_source, seed, settings.noise_scale)
    latents_base = model.linear_base(latents_source)
    source = latents_source.to(dtype)
    base_input = latents_base.to(dtype)
    positive_hff, positive_mask = hff_inputs(settings.hff, device)
    negative_hff, negative_mask = hff_inputs(settings.negative_hff, device)
    use_guidance = settings.cfg != 1.0
    sigmas = shift_sigmas(torch.linspace(1.0, 0.0, settings.steps + 1, device=device), settings.shift)
    for current_sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        sigma_batch = current_sigma.expand(1)
        velocity = model(samples.to(dtype), sigma_batch, source, base_input, positive_hff, positive_mask).float()
        if use_guidance:
            negative_velocity = model(
                samples.to(dtype), sigma_batch, source, base_input, negative_hff, negative_mask
            ).float()
            velocity = negative_velocity + settings.cfg * (velocity - negative_velocity)
        samples = samples + (next_sigma - current_sigma) * velocity
        on_step()
    return model.from_residual(samples, latents_base)


def translate_each(
    latents: torch.Tensor,
    device: torch.device,
    translate_one: Callable[[torch.Tensor, int], torch.Tensor],
) -> torch.Tensor:
    """
    args:
        latents: [B, 24, (1,) h, w], ComfyUI H3-Image latents
        translate_one: (normalized H3 latents [1, 24, h_padded, w_padded], batch index) -> [1, 32, 2h_padded, 2w_padded]
    returns:
        latents: [B, 128, h, w], ComfyUI FLUX.2 latents, dtype: torch.float32, on the CPU
    """
    latents = to_image_latents(latents)
    height, width = latents.shape[2:]
    results = []
    for index in range(latents.shape[0]):
        source = pad_to_window_grid(latents[index : index + 1].to(device).float())
        translated = translate_one(source, index)[:, :, : 2 * height, : 2 * width]
        results.append(patchify_latents(translated).cpu())
    return torch.cat(results)


@torch.no_grad()
def translate_latents(
    model: H3TranslatorTransformer,
    latents: torch.Tensor,
    settings: TranslateSettings,
    device: torch.device,
    on_step: Callable[[], None],
) -> torch.Tensor:
    """
    args:
        latents: [B, 24, (1,) h, w], ComfyUI H3-Image latents
    returns:
        latents: [B, 128, h, w], ComfyUI FLUX.2 latents, dtype: torch.float32, on the CPU
    """
    return translate_each(
        latents,
        device,
        lambda source, index: sample_translation(model, source, settings, settings.seed + index, on_step),
    )


@torch.no_grad()
def translate_latents_single_step(
    student: H3StudentTransformer,
    latents: torch.Tensor,
    settings: DistilledTranslateSettings,
    device: torch.device,
    on_sample: Callable[[], None],
) -> torch.Tensor:
    """
    args:
        latents: [B, 24, (1,) h, w], ComfyUI H3-Image latents
    returns:
        latents: [B, 128, h, w], ComfyUI FLUX.2 latents, dtype: torch.float32, on the CPU
    """
    dtype = next(student.parameters()).dtype
    hff = torch.full((1,), float("nan") if settings.hff is None else settings.hff, device=device)
    guidance = torch.full((1,), settings.guidance, device=device)

    def translate_one(source: torch.Tensor, index: int) -> torch.Tensor:
        noise = make_noise(source, settings.seed + index, settings.noise_scale)
        translated = translate_single_step(student, source, hff, guidance, noise, dtype)
        on_sample()
        return translated

    return translate_each(latents, device, translate_one)
