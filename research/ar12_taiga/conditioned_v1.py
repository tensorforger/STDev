"""Test a pretrained RGB readout and direct code modulation at two upsampling stages."""

from typing import TYPE_CHECKING

import torch
from pyramid_v1 import Context, renderer
from safetensors import safe_open
from torch import Tensor, nn

from stdev.paths import EXPORTS_DIRECTORY
from stdev.pipelines.taiga.tiles import Footprint, tiled_rgb
from stdev.pipelines.vae.decoder import ARCHITECTURES, Pyramid, Residual, Window
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE
from stdev.weights import weight_path

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["Conditioned", "build", "decode", "renderer"]


def teacher() -> tuple[Pyramid, Tensor]:
    """Get the Ay medium joint readout and the constant interior opacity code [16]."""
    package = SteppeRGBAVAE(
        EXPORTS_DIRECTORY / "steppe_rgba_vae_wit_v1_bf16.safetensors",
        device="cpu",
        dtype=torch.float32,
    )
    codec = package.model
    opacity = codec.encode_alpha(torch.ones(1, 1, 256, 256))
    alpha = opacity[0, :, 0, 16, 16].clone()
    return codec.decoder, alpha


def alignment(source: str) -> dict[str, Tensor]:
    """Initial 3×3 ridge kernels, raw Ay mean and scale from the source's released translator."""
    path = weight_path(f"steppe_{source}_to_ay_1step")
    with safe_open(path, framework="pt", device="cpu") as file:
        return {
            name: file.get_tensor("stats." + name).float()
            for name in ("kernel", "bias", "center", "scale")
        }


def fuse(stem: nn.Conv2d, readout: Pyramid, stats: dict[str, Tensor], alpha: Tensor) -> None:
    """Compose the affine map to raw RGB codes with two 1×1 projections.

    args:
        stem: [p*D,C,3,3] convolution on the native C-channel mean, p is 1 or 4
        readout: joint Ay WiT readout with two projections from 48 raw channels
        stats: ridge [p*32,C,3,3], offset [p*32], center and scale [1,32,1,1]
        alpha: [16] interior unnormalized opacity code for an opaque image
    """
    projected = torch.cat([readout[0].weight, readout.condition.weight], 0).flatten(1)
    offset = torch.cat([readout[0].bias, readout.condition.bias], 0)
    offset = offset + projected[:, 32:] @ alpha + projected[:, :32] @ stats["center"].flatten()
    linear = projected[:, :32] * stats["scale"].flatten()
    kernel = stats["kernel"].unflatten(0, (32, -1))
    bias = stats["bias"].reshape(32, -1)
    composed = torch.einsum("dc,cpihw->dpihw", linear, kernel).flatten(0, 1)
    stem.weight.copy_(composed)
    stem.bias.copy_((linear @ bias + offset[:, None]).flatten())


class Conditioned(nn.Module):
    """Use a shared whole-frame descriptor to steer window attention and both subpixel blocks."""

    def __init__(
        self,
        source: str,
        width: int = 384,
        depth: int = 4,
        middle: int = 192,
        fine: int = 96,
        context: int = 128,
        condition: bool = True,
    ) -> None:
        super().__init__()
        self.source = source
        self.stride = 16 if source == "h3" else 8
        self.depth = depth
        self.width = width
        self.middle = middle
        self.fine = fine
        self.condition = condition
        channels = width + 2 * (middle + fine) if condition else width
        inputs = 24 if source == "h3" else 32
        self.stem = nn.Sequential(
            nn.Conv2d(inputs, channels * (4 if source == "h3" else 1), 3, padding=1),
            nn.PixelShuffle(2) if source == "h3" else nn.Identity(),
        )
        self.context = Context(inputs, context, channels)
        nn.init.zeros_(self.context.project[-1].weight)
        nn.init.zeros_(self.context.project[-1].bias)
        self.trunk = nn.Sequential(*(Window(width, 4 * (index % 2)) for index in range(depth)))
        self.coarse = nn.Sequential(nn.Conv2d(width, 4 * middle, 3, padding=1), nn.PixelShuffle(2))
        self.coarse_block = Residual(middle)
        self.detail = nn.Sequential(nn.Conv2d(middle, 4 * fine, 3, padding=1), nn.PixelShuffle(2))
        self.detail_block = Residual(fine)
        self.output = nn.Sequential(nn.Conv2d(fine, 12, 3, padding=1), nn.PixelShuffle(2))

    @torch.no_grad()
    def initialize_ay(self) -> None:
        """Transfer all shared RGB weights and fold the opaque joint input into the stem bias."""
        config = ARCHITECTURES["wit"]
        if not self.condition or (self.width, self.depth, self.middle, self.fine) != (
            config.width,
            config.depth,
            config.middle,
            config.fine,
        ):
            raise ValueError("Use the Ay medium dimensions with conditioning")
        readout, alpha = teacher()
        fuse(self.stem[0], readout, alignment(self.source), alpha)
        for current, original in (
            (self.trunk, readout[1]),
            (self.coarse[0], readout[2]),
            (self.coarse_block, readout[4]),
            (self.detail[0], readout[5]),
            (self.detail_block, readout[7]),
        ):
            current.load_state_dict(original.state_dict(), strict=True)
        self.output[0].weight.copy_(readout[8].weight[:12])
        self.output[0].bias.copy_(readout[8].bias[:12])

    def local(self, codes: Tensor, descriptor: Tensor) -> Tensor:
        """Clean [B,C,h,w] means and full-frame [B,2D,1,1] affine to signed RGB [B,3,H,W]."""
        gain, bias = descriptor.chunk(2, 1)
        features = torch.addcmul(bias, self.stem(codes), 1 + gain)
        trunk = features[:, : self.width].contiguous(memory_format=torch.channels_last)
        coarse = self.coarse(self.trunk(trunk))
        if self.condition:
            low, high = features[:, self.width :].split((2 * self.middle, 2 * self.fine), 1)
            coarse = Pyramid.modulate(coarse, low, 2)
        detail = self.detail(self.coarse_block(coarse))
        if self.condition:
            detail = Pyramid.modulate(detail, high, 4)
        return self.output(self.detail_block(detail))

    def forward(self, codes: Tensor, frame: Tensor | None = None) -> Tensor:
        """Clean local [B,C,h,w] means with optional full image in the same layout to signed RGB."""
        return self.local(codes, self.context(codes if frame is None else frame))


def build(plan: "Plan", initialize: bool) -> Conditioned:
    model = Conditioned(plan.source, **plan.network)
    if initialize and plan.initial is None and plan.options.get("transfer", False):
        model.initialize_ay()
    return model


def decode(
    model: Conditioned, codes: Tensor, core: int = 0, destination: torch.device | str | None = None
) -> Tensor:
    """Clean [B,24,h,w] or [B,32,h,w] means to [B,3,H,W] nominal unit-range RGB."""
    inputs = codes.to(dtype=next(model.parameters()).dtype, memory_format=torch.channels_last)
    descriptor = model.context(inputs)

    def predict(region: Tensor, top: int, left: int) -> Tensor:
        """[B,C,h,w] aligned means to FP32 unit RGB [B,3,H,W] using the common global descriptor."""
        local = region.contiguous(memory_format=torch.channels_last)
        return model.local(local, descriptor).float() * 0.5 + 0.5

    if not core:
        pixels = predict(inputs, 0, 0)
        return pixels if destination is None else pixels.to(destination)
    footprint = Footprint.pyramid(model.stride, "window", model.depth)
    return tiled_rgb(inputs, predict, footprint, core, destination)
