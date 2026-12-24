"""Shared context, finite receptive fields and memory-bounded RGB rendering."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Footprint:
    """Pixel stride, tile grid and conservative input margin in pixels."""

    stride: int
    alignment: int
    margin: int

    def __post_init__(self) -> None:
        if (
            self.stride <= 0
            or self.alignment <= 0
            or self.alignment % self.stride
            or self.margin % self.alignment
        ):
            raise ValueError(self)
        if self.alignment < self.stride or self.margin < 0:
            raise ValueError(self)

    @classmethod
    def pyramid(cls, stride: int, kind: str, depth: int) -> "Footprint":
        """Bound every dependency, including phase shifts and the final subpixel convolutions."""
        if kind == "preview":
            cells, alignment = 3, 16
        elif kind == "conv":
            cells, alignment = 2 * depth + 4, 16
        elif kind == "window":
            cells, alignment = 8 * depth + 4, 64
        else:
            raise ValueError(kind)
        radius = stride + 8 * cells
        return cls(stride, alignment, (radius + alignment - 1) // alignment * alignment)


@dataclass(frozen=True)
class Center:
    """Final output rectangle in pixels, relative to the current feature tile."""

    top: int
    left: int
    height: int
    width: int

    def crop(self, features: Tensor, margin: int = 0, stride: int = 1) -> Tensor:
        """Keep a [B,C,h,w] center and any available margin, both specified in final pixels."""
        if (
            margin < 0
            or stride <= 0
            or any(
                length % stride for length in (self.top, self.left, self.height, self.width, margin)
            )
        ):
            raise ValueError((self, margin, stride))
        return features[
            ...,
            max(0, self.top - margin) // stride : (self.top + self.height + margin) // stride,
            max(0, self.left - margin) // stride : (self.left + self.width + margin) // stride,
        ]

    def inside(self, margin: int) -> "Center":
        """Locate the same center after a preceding crop."""
        return Center(min(self.top, margin), min(self.left, margin), self.height, self.width)


def window_margin(shifts: Sequence[int], tail: int = 0) -> int:
    """Conservative aligned margin, in cells, for an aligned output region and 3×3 MLPs."""
    start, end = -tail, tail
    for shift in reversed(shifts):
        start = (start - 1 + shift) // 8 * 8 - shift
        end = (end + 1 + shift + 7) // 8 * 8 - shift
    return (max(-start, end) + 7) // 8 * 8


def window_center(
    blocks: torch.nn.Sequential, features: Tensor, center: Center, tail: int = 4
) -> Tensor:
    """Return the stride-eight [B,D,h,w] center with enough cells for the remaining readout.

    Window origins stay aligned on a 64-pixel grid between blocks. The final
    four-cell halo covers three 3×3 subpixel projections and two residual blocks.
    """
    shifts = [layer.shift for layer in blocks]
    for index, layer in enumerate(blocks):
        margin = 8 * window_margin(shifts[index:], tail)
        hidden = center.crop(features, margin, 8).contiguous(memory_format=torch.channels_last)
        features = layer(hidden)
        center = center.inside(margin)
    return center.crop(features, 8 * tail, 8).contiguous(memory_format=torch.channels_last)


def tiled_centers(
    codes: Tensor,
    predict: Callable[[Tensor, int, int, Center], Tensor],
    footprint: Footprint,
    core: int,
    destination: torch.device | str | None = None,
) -> Tensor:
    """Render nonoverlapping centers using a callback with the complete image context already bound.

    args:
        codes: [B,C,h,w] floating clean means on the decoder device, channel order NCHW
        predict: region, origin in pixels and output bounds to [B,3,H,W] RGB of the center only
        footprint: stride, origin alignment and margin in output pixels
        core: positive multiple of the alignment, in output pixels
        destination: output device, optionally CPU to keep the assembled image out of VRAM
    returns:
        image: [B,3,h*stride,w*stride] FP32 RGB in nominal [0,1], unclamped
    """
    if core < footprint.alignment or core % footprint.alignment:
        raise ValueError(f"Tile core must be a positive multiple of {footprint.alignment} pixels")
    if codes.ndim != 4 or min(codes.shape) <= 0 or not codes.is_floating_point():
        raise ValueError("Expected nonempty [B,C,h,w] floating codes")
    stride = footprint.stride
    size = core // stride
    margin = footprint.margin // stride
    batch, _, height, width = codes.shape
    image = torch.empty(
        (batch, 3, height * stride, width * stride),
        device=codes.device if destination is None else destination,
        dtype=torch.float32,
    )
    for top in range(0, height, size):
        for left in range(0, width, size):
            bottom, right = min(height, top + size), min(width, left + size)
            y, x = max(0, top - margin), max(0, left - margin)
            source = codes[..., y : bottom + margin, x : right + margin]
            bounds = Center(
                (top - y) * stride,
                (left - x) * stride,
                (bottom - top) * stride,
                (right - left) * stride,
            )
            tile = predict(source, y * stride, x * stride, bounds)
            if tile.shape != (batch, 3, bounds.height, bounds.width):
                raise ValueError(f"Wrong tile shape {tile.shape}")
            image[..., top * stride : bottom * stride, left * stride : right * stride].copy_(tile)
            del tile
    return image


def tiled_rgb(
    codes: Tensor,
    predict: Callable[[Tensor, int, int], Tensor],
    footprint: Footprint,
    core: int,
    destination: torch.device | str | None = None,
) -> Tensor:
    """Render [B,C,h,w] means to unit-scale RGB [B,3,H,W] with the full margin until the last layer."""

    def full_tile(region: Tensor, top: int, left: int, bounds: Center) -> Tensor:
        """A local [B,C,h,w] code region to unit RGB [B,3,H,W] at the specified center."""
        pixels = predict(region, top, left)
        height, width = (side * footprint.stride for side in region.shape[-2:])
        if pixels.shape != (len(region), 3, height, width):
            raise ValueError(f"Wrong tile shape {pixels.shape}")
        return bounds.crop(pixels)

    return tiled_centers(codes, full_tile, footprint, core, destination)
