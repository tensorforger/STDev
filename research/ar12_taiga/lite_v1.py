"""Compact decoders with an inexpensive global affine and extra work near the code resolution."""

from typing import TYPE_CHECKING

import torch
from pyramid_v1 import Pyramid, renderer
from torch import Tensor, nn

from stdev.pipelines.taiga.tiles import Footprint, tiled_rgb
from stdev.pipelines.vae.decoder import Residual, Window

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["Lite", "build", "decode", "initialize", "renderer"]


class ShortBlock(nn.Module):
    """Two local convolutions with one activation. The zero output starts at the identity."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1)
        )
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)

    def forward(self, features: Tensor) -> Tensor:
        """[B,C,H,W] feature map to a residual map of the same shape and dtype."""
        return torch.add(features, self.branch(features), alpha=0.25)


def stack(kind: str, depth: int, width: int) -> nn.Sequential:
    if kind == "window":
        return nn.Sequential(*(Window(width, (i % 2) * 4) for i in range(depth)))
    if kind == "short":
        return nn.Sequential(*(ShortBlock(width) for _ in range(depth)))
    if kind == "normalized":
        return nn.Sequential(*(Residual(width) for _ in range(depth)))
    raise ValueError(kind)


class Lite(Pyramid):
    """Progressive preview with optional residual refinement before either of the first two shuffles."""

    def __init__(
        self,
        source: str,
        width: int = 128,
        middle: int = 64,
        fine: int = 32,
        context: int = 128,
        depth: int = 2,
        mid_depth: int = 0,
        block: str = "short",
        direct: bool = False,
    ) -> None:
        super().__init__(source, "preview", width, 0, middle, fine, context)
        self.coarse = stack(block, depth, width)
        self.detail = stack("short", mid_depth, middle)
        self.direct = direct
        if self.direct:
            self.upsample = self.upsample[:3]
            self.head = nn.Sequential(nn.Conv2d(middle, 48, 3, padding=1), nn.PixelShuffle(4))
        alignment = 64 if block == "window" else 16
        cells = 3 + depth * (8 if block == "window" else 2) + mid_depth
        radius = self.stride + 8 * cells
        self.footprint = Footprint(
            self.stride, alignment, (radius + alignment - 1) // alignment * alignment
        )

    def local(self, codes: Tensor, descriptor: Tensor) -> Tensor:
        """Clean [B,C,h,w] means and [B,2*width,1,1] shared descriptor to signed RGB [B,3,H,W]."""
        gain, bias = descriptor.chunk(2, 1)
        features = torch.addcmul(bias, self.stem(codes), 1 + gain)
        hidden = self.trunk(self.coarse(features))
        middle = self.upsample[2](self.upsample[1](self.upsample[0](hidden)))
        middle = self.detail(middle)
        if self.direct:
            return self.head(middle)
        fine = self.upsample[5](self.upsample[4](self.upsample[3](middle)))
        return self.upsample[7](self.upsample[6](fine))


def build(plan: "Plan", initialize: bool) -> Lite:
    return Lite(plan.source, **plan.network)


def initialize(model: Lite, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Accept a known preview parent or a prior Lite checkpoint with all matching shapes."""
    missing, extra = model.load_state_dict(weights, strict=False)
    allowed = ("coarse.", "detail.", "head.")
    retired = ("upsample.3.", "upsample.6.")
    if any(not name.startswith(allowed) for name in missing):
        raise ValueError((plan.name, missing))
    if extra and (not model.direct or any(not name.startswith(retired) for name in extra)):
        raise ValueError((plan.name, extra))


def decode(
    model: Lite, codes: Tensor, core: int = 0, destination: torch.device | str | None = None
) -> Tensor:
    """[B,24,h,w] or [B,32,h,w] native means to [B,3,H,W] FP32 nominal unit RGB."""
    inputs = codes.to(dtype=next(model.parameters()).dtype, memory_format=torch.channels_last)
    descriptor = model.context(inputs)

    def predict(local: Tensor, top: int, left: int) -> Tensor:
        """Decode the aligned NCHW code region to FP32 nominal unit RGB [B,3,H,W]."""
        local = local.contiguous(memory_format=torch.channels_last)
        return model.local(local, descriptor).float() * 0.5 + 0.5

    if not core:
        pixels = predict(inputs, 0, 0)
        return pixels if destination is None else pixels.to(destination)
    return tiled_rgb(inputs, predict, model.footprint, core, destination)
