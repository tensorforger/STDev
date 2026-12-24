"""Evaluate the global conditioning path in tiles while retaining the full frame on the host."""

import torch
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.flux2.model import SourceEncoder


def convolve(layer: nn.Conv2d, image: Tensor, extent: int) -> Tensor:
    """Apply a same-size convolution with exact neighborhoods, including the exterior padding.

    args:
        image: floating CPU [B,C,H,W] with the convolution's dtype
        extent: maximum retained edge length in latent cells
    returns:
        features: CPU [B,D,H,W] with contiguous channel vectors
    """
    if (
        image.device.type != "cpu"
        or image.dtype != layer.weight.dtype
        or image.ndim != 4
        or extent < 1
        or layer.stride != (1, 1)
        or layer.dilation != (1, 1)
        or layer.padding_mode != "zeros"
        or layer.kernel_size != tuple(2 * margin + 1 for margin in layer.padding)
    ):
        raise ValueError("Expected a stride-one, symmetrically padded CPU image convolution")
    batch, _, height, width = image.shape
    my, mx = layer.padding
    output = torch.empty(
        (batch, layer.out_channels, height, width),
        device="cpu",
        dtype=image.dtype,
        memory_format=torch.channels_last,
    )
    for top in range(0, height, extent):
        y = max(0, top - my)
        bottom = min(height, top + extent)
        for left in range(0, width, extent):
            x = max(0, left - mx)
            right = min(width, left + extent)
            source = image[..., y : bottom + my, x : right + mx]
            patch = source.contiguous(memory_format=torch.channels_last).to(layer.weight.device)
            values = layer(patch)
            center = values[..., top - y : bottom - y, left - x : right - x]
            output[..., top:bottom, left:right].copy_(center)
            del values, center, patch
    return output


def activate(norm: nn.GroupNorm, image: Tensor) -> Tensor:
    """Normalize an entire CPU [B,D,H,W] frame with the trained affine and apply SiLU."""
    dtype = torch.float64 if image.dtype == torch.float64 else torch.float32
    normalized = functional.group_norm(
        image,
        norm.num_groups,
        norm.weight.to(device="cpu", dtype=dtype),
        norm.bias.to(device="cpu", dtype=dtype),
        norm.eps,
    )
    return functional.silu(normalized, inplace=True)


def conditioning(encoder: SourceEncoder, image: Tensor, extent: int) -> Tensor:
    """Compute the full spatial conditioner while bounding each device convolution.

    args:
        image: [B,C,H/16,W/16] CPU means packed for the source encoder
        extent: maximum convolution tile side in stride-16 cells
    returns:
        field: [B,K,H/16,W/16] CPU grid with full-frame group statistics
    """
    field = convolve(encoder.input_conv, image, extent)
    for block in encoder.blocks:
        first = convolve(block.conv_first, activate(block.norm_first, field), extent)
        second = convolve(block.conv_second, activate(block.norm_second, first), extent)
        field.add_(second)
        del first, second
    return activate(encoder.upsample_norm, field)


def prepare(
    encoder: SourceEncoder, align: nn.Conv2d, inputs: Tensor, stride: int, core: int
) -> tuple[Tensor, Tensor]:
    """Build an aligned base and a shared condition with full-image fields in host memory.

    args:
        inputs: floating CPU normalized native codes [B,C,H/s,W/s] with s in {8,16}
        stride: native pixel stride s with H and W divisible by 16
        core: positive RGB tile edge in pixels, a multiple of 64
    returns:
        base: [B,32,H/8,W/8] standardized initial estimate
        context: [B,K,H/16,W/16] activated full-image condition
    """
    if core < 64 or core % 64 or stride not in (8, 16):
        raise ValueError((core, stride))
    extent = core // 8
    field = inputs if stride == 16 else functional.pixel_unshuffle(inputs, 2)
    context = conditioning(encoder, field, extent)
    del field
    base = convolve(align, inputs, extent)
    if stride == 16:
        base = functional.pixel_shuffle(base, 2)
    return base, context
