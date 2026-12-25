"""Keep the encoder statistics of the entire input and supervise a window-aligned crop."""

import sys

import torch
from routes import Translation, Upscale
from torch import Tensor, nn
from torch.nn import functional

from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.ayvae.translator import align
from stdev.pipelines.flux2.model import shift_sigmas

sys.path.append(str(RESEARCH_DIRECTORY / "ar12_taiga"))
from multiscale_v1 import crop_spatial


def shared(model: nn.Module, source: Tensor, origins: Tensor, side: int) -> Tensor:
    """Full [B,C,H/16,W/16] conditioning and pixel offsets [B,2] to local [B,D,s/8,s/8]."""
    encoder = model.source_encoder
    hidden = encoder.blocks(encoder.input_conv(source))
    grid = functional.silu(encoder.upsample_norm(hidden))
    selected = crop_spatial(grid, origins, side // 16, side // 16, 16)
    return encoder.output(functional.pixel_shuffle(encoder.upsample(selected), 2))


def velocity(
    model: nn.Module, condition: Tensor, state: Tensor, base: Tensor, grid: Tensor
) -> Tensor:
    """Condition [B,D], noise and base [B,C,h,w], features [B,F,h,w] to FP32 velocity [B,C,h,w]."""
    inputs = torch.cat((state.bfloat16(), base.bfloat16()), 1).contiguous(
        memory_format=torch.channels_last
    )
    tokens = (model.input_conv(inputs) + grid).movedim(1, -1).contiguous()
    for i, block in enumerate(model.blocks):
        if model.training and i < model.checkpointed_blocks:
            tokens = torch.utils.checkpoint.checkpoint(
                block, tokens, condition, use_reentrant=False
            )
        else:
            tokens = block(tokens, condition)
    offset, scale = model.output_modulation(condition)[:, None, None].chunk(2, -1)
    tokens = model.output_norm(tokens) * (1 + scale) + offset
    return model.output(tokens).movedim(-1, 1).float()


def translate(
    translator: Translation, codes: Tensor, noise: Tensor, origins: Tensor, gradients: int = 1
) -> Tensor:
    """Full native means [B,C,h,w], noise [B,K,s,s], offsets [B,2] to raw Ay [B,K,s,s]."""
    model = translator.model
    side = noise.shape[-1]
    source = codes if model.rgba or model.packed else functional.pixel_unshuffle(codes, 2)
    grid = shared(model, source.bfloat16(), origins, side * 8)
    with torch.autocast("cuda", enabled=False):
        full = align(codes.float(), translator.stats)
        base = crop_spatial(full, origins, side, side, 8)
    zeros = codes.new_zeros(len(codes), dtype=torch.float32)
    times = shift_sigmas(torch.linspace(1, 0, translator.calls + 1, device=codes.device), 1.25)
    residual = noise
    previous = None
    last = 1.0
    for index, (time, delta) in enumerate(zip(times[:-1], times.diff(), strict=True)):
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and index >= translator.calls - gradients
        ):
            condition = model.conditioning(time.expand(len(codes)), zeros, zeros.bool())
            current = velocity(model, condition, residual, base, grid)
            estimate = (
                current
                if previous is None
                else current + 0.55 * (delta / last) * (current - previous)
            )
            residual = residual + delta * estimate
            previous, last = current, delta
    stats = translator.stats
    return (base + stats["std"] * residual) * stats["scale"] + stats["center"]


def enlarge(
    upscaler: Upscale, raw: Tensor, noise: Tensor, origins: Tensor, hff: Tensor | None = None
) -> Tensor:
    """Raw Ay [B,48,h,w], Gaussian [B,48,s,s], pixel offsets [B,2], HFF [B] to raw local [B,48,s,s]."""
    stats = upscaler.stats
    model = upscaler.model
    side = noise.shape[-1]
    source = (raw - stats["center"]) / stats["scale"]
    base = functional.interpolate(source, scale_factor=2, mode="bilinear", align_corners=False)
    base = crop_spatial(base, origins, side, side, 8)
    with torch.autocast("cuda", torch.bfloat16, enabled=model.training, cache_enabled=False):
        grid = shared(model, source.bfloat16(), origins, side * 8)
        ones = raw.new_ones(len(raw))
        mask = torch.full_like(ones, hff is not None, dtype=torch.bool)
        condition = model.conditioning(ones, ones * 0 if hff is None else hff, mask, ones)
        condition_base = functional.interpolate(
            source.bfloat16(), scale_factor=2, mode="bilinear", align_corners=False
        )
        local_base = crop_spatial(condition_base, origins, side, side, 8)
        current = velocity(model, condition, noise, local_base, grid)
    return base * stats["scale"] + stats["center"] + (noise - current) * stats["residual"]
