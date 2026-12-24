"""Taiga's first decoder family. A whole-image descriptor controls a tileable stride-8 pyramid."""

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from stdev.pipelines.vae.decoder import Residual, Window

if TYPE_CHECKING:
    from interface import Decoder, Plan


class Context(nn.Module):
    """Learn a pooled descriptor on the complete stride-16 code grid."""

    def __init__(self, inputs: int, hidden: int, width: int) -> None:
        super().__init__()
        self.reduce = nn.Sequential(
            nn.PixelUnshuffle(2) if inputs == 32 else nn.Identity(),
            nn.Conv2d(128 if inputs == 32 else inputs, hidden, 1),
            nn.SiLU(),
        )
        self.project = nn.Sequential(
            nn.Linear(hidden, 2 * hidden), nn.SiLU(), nn.Linear(2 * hidden, 2 * width)
        )

    def forward(self, frame: Tensor) -> Tensor:
        """[B,24,H/16,W/16] or [B,32,H/8,W/8] clean means to [B,2*width,1,1] scale and offset."""
        values = self.reduce(frame).mean((2, 3), dtype=torch.float32)
        return self.project(values.to(frame.dtype))[:, :, None, None]


class Pyramid(nn.Module):
    """Use a single global descriptor in all tiles, with a local residual or attention path."""

    def __init__(
        self,
        source: str,
        kind: str = "conv",
        width: int = 192,
        depth: int = 4,
        middle: int = 96,
        fine: int = 48,
        context: int = 128,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.depth = depth
        self.stride = 16 if source == "h3" else 8
        inputs = 24 if source == "h3" else 32
        self.stem = nn.Sequential(
            nn.Conv2d(inputs, 4 * width if source == "h3" else width, 3, padding=1),
            nn.PixelShuffle(2) if source == "h3" else nn.Identity(),
        )
        self.context = Context(inputs, context, width)
        if kind == "conv":
            self.trunk = nn.Sequential(*(Residual(width) for _ in range(depth)))
        elif kind == "window":
            self.trunk = nn.Sequential(*(Window(width, (i % 2) * 4) for i in range(depth)))
        elif kind == "preview":
            self.trunk = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        else:
            raise ValueError(kind)
        self.upsample = nn.Sequential(
            nn.Conv2d(width, middle * 4, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(middle) if kind != "preview" else nn.SiLU(),
            nn.Conv2d(middle, fine * 4, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(fine) if kind != "preview" else nn.SiLU(),
            nn.Conv2d(fine, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def local(self, codes: Tensor, descriptor: Tensor) -> Tensor:
        """[B,C,h,w] crop and [B,2*width,1,1] descriptor to signed RGB [B,3,stride*h,stride*w]."""
        gain, bias = descriptor.chunk(2, 1)
        hidden = torch.addcmul(bias, self.stem(codes), 1 + gain)
        return self.upsample(self.trunk(hidden))

    def forward(self, codes: Tensor, frame: Tensor | None = None) -> Tensor:
        """Normalized [B,C,h,w] crop with optional full means [B,C,H,W] to signed RGB, stride 8 or 16."""
        return self.local(codes, self.context(codes if frame is None else frame))


def build(plan: "Plan", initialize: bool) -> Pyramid:
    return Pyramid(plan.source, **plan.network)


def renderer(model: Pyramid, plan: "Plan") -> tuple["Decoder", dict]:
    from references import split

    model.eval().requires_grad_(False).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )

    def decode(codes: Tensor) -> Tensor:
        """[B,C,h,w] normalized FP32 to RGB [B,3,H,W] in nominal [0,1]."""
        inputs = codes.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
        return model(inputs).float() * 0.5 + 0.5

    return split(decode, 4), {}
