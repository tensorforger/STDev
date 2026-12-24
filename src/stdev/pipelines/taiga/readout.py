"""Trim intermediate feature tiles before the expensive last upsampling stages."""

import torch
from torch import Tensor

from stdev.pipelines.taiga.tiles import Center, Footprint, tiled_centers, window_center
from stdev.pipelines.vae.decoder import Pyramid
from stdev.pipelines.vae.model import Decoder2D


def reduce_margin(features: Tensor, center: Center, margin: int, stride: int) -> Tensor:
    """Keep the [B,C,h,w] NCHW center plus the specified halo in final output pixels."""
    return center.crop(features, margin, stride).contiguous(memory_format=torch.channels_last)


def detail_tile(model: Decoder2D, codes: Tensor, center: Center) -> Tensor:
    """Raw Ay and optional native [B,D,h,w] region at stride eight to signed [B,3,H,W] center.

    Each stage has six spatial convolutions and one interpolation filter.
    The last 3×3 RGB filter needs one extra pixel. Working backward,
    keep 4, 6 and 7 feature cells before the three upsampling operations.
    """
    if model.num_resolutions != 4 or any(len(layer.block) != 3 for layer in model.up):
        raise ValueError("Unexpected RGB decoder geometry")
    features = model.mid(model.conv_in(codes), zq=codes)
    for level, margin in ((3, 56), (2, 24), (1, 8), (0, 0)):
        stage = model.up[level]
        for block in stage.block:
            features = block(features, codes)
        if level:
            features = reduce_margin(features, center, margin, 2**level)
            codes = reduce_margin(codes, center, margin, 8)
            center = center.inside(margin)
            features = stage.upsample(features)
    pixels = model.conv_out(model.nonlinearity(model.norm_out(features, codes)))
    return center.crop(pixels)


def medium_tile(model: Pyramid, codes: Tensor, center: Center) -> Tensor:
    """Ay codes and optional features [B,D,h,w] to signed [B,3,H,W] with four readout halo cells."""
    hidden = window_center(model[1], model[0](codes), center)
    codes = reduce_margin(codes, center, 32, 8)
    low, high = model.condition(codes).tensor_split((2 * model.middle,), dim=1)
    middle = model[4](model.modulate(model[3](model[2](hidden)), low, 2))
    fine = model[7](model.modulate(model[6](model[5](middle)), high, 4))
    return center.inside(32).crop(model[9](model[8](fine)))


def readout(
    model: Decoder2D | Pyramid,
    codes: Tensor,
    core: int,
    destination: torch.device | str | None,
) -> Tensor:
    """Decode raw Ay means and optional features [B,D,h,w] to FP32 nominal unit RGB [B,3,8h,8w]."""
    if not core:
        result = model(codes.contiguous(memory_format=torch.channels_last)).float() * 0.5 + 0.5
        return result if destination is None else result.to(destination)

    device = next(model.parameters()).device

    def render(region: Tensor, top: int, left: int, center: Center) -> Tensor:
        """[B,D,h,w] local raw region to its [B,3,H,W] RGB center, unit scale."""
        local = region.contiguous(memory_format=torch.channels_last).to(device)
        if isinstance(model, Pyramid):
            pixels = medium_tile(model, local, center)
        else:
            pixels = detail_tile(model, local, center)
        return pixels.float() * 0.5 + 0.5

    return tiled_centers(codes, render, Footprint(8, 64, 192), core, destination)
