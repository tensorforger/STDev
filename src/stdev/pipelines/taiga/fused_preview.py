"""Fold pointwise preview work into the post-convolution image rearrangement."""

import torch
import triton
import triton.language as tl
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.taiga.direct import Direct
from stdev.pipelines.taiga.tiles import Center, tiled_centers


@triton.jit
def finish_projection(
    raw: tl.tensor,
    bias: tl.tensor,
    skip: tl.tensor,
    descriptor: tl.tensor,
    result: tl.tensor,
    elements: tl.constexpr,
    frame_size: tl.constexpr,
    width: tl.constexpr,
    channels: tl.constexpr,
    scale: tl.constexpr,
    residual: tl.constexpr,
    activate: tl.constexpr,
    rgb: tl.constexpr,
    precision: tl.constexpr,
    block: tl.constexpr,
) -> None:
    """Shuffle phase-major [B,h,w,s,s,C], add bias, optional residual, descriptor and SiLU."""
    out = tl.program_id(0) * block + tl.arange(0, block)
    live = out < elements
    location = out // (scale * channels)
    y = location // width
    index = (
        (y // scale * width + location % width) * scale + y % scale
    ) * scale * channels + out % (scale * channels)
    values = tl.load(raw + index, mask=live, other=0).to(tl.float32)
    offsets = tl.load(bias + index % (channels * scale * scale)).to(tl.float32)
    values = (values + offsets).to(precision).to(tl.float32)
    if skip is not None:
        shortcut = tl.load(skip + out, mask=live, other=0).to(tl.float32)
        values = (shortcut + residual * values).to(precision).to(tl.float32)
    if descriptor is not None:
        condition = out // frame_size * (2 * channels) + out % channels
        gain = tl.load(descriptor + condition, mask=live, other=0).to(tl.float32)
        gain = (gain + 1.0).to(precision).to(tl.float32)
        shift = tl.load(descriptor + condition + channels, mask=live, other=0).to(tl.float32)
        values = (gain * values + shift).to(precision).to(tl.float32)
    if activate:
        values = values / (1.0 + tl.exp(-values))
    if rgb:
        values = 0.5 * values + 0.5
    tl.store(result + out, values, mask=live)


class Projection(nn.Module):
    """Fixed-weight NHWC convolution with a specialized final operation."""

    def __init__(
        self,
        layer: nn.Conv2d,
        scale: int = 1,
        activate: bool = True,
        rgb: bool = False,
        residual: float = 1.0,
    ) -> None:
        super().__init__()
        if (
            layer.groups != 1
            or layer.bias is None
            or layer.stride != (1, 1)
            or layer.dilation != (1, 1)
        ):
            raise ValueError("Expected a biased unit-stride convolution")
        if scale not in (1, 2, 4, 8) or layer.out_channels % scale**2:
            raise ValueError((scale, layer.out_channels))
        channels = layer.out_channels // scale**2
        order = (
            torch.arange(layer.out_channels, device=layer.weight.device)
            .reshape(channels, -1)
            .T.flatten()
        )
        self.register_buffer(
            "weight", layer.weight.detach()[order].contiguous(memory_format=torch.channels_last)
        )
        self.register_buffer("bias", layer.bias.detach()[order].contiguous())
        self.padding = layer.padding
        self.scale = scale
        self.channels = channels
        self.activate = activate
        self.residual = residual
        self.rgb = rgb

    def forward(
        self, inputs: Tensor, skip: Tensor | None = None, descriptor: Tensor | None = None
    ) -> Tensor:
        """NCHW [B,D,h,w] to [B,C,sh,sw], optional matched skip and [B,2C,1,1] affine."""
        raw = functional.conv2d(inputs, self.weight, padding=self.padding)
        batch, _, h, w = raw.shape
        shape = (batch, self.channels, h * self.scale, w * self.scale)
        if raw.numel() >= 2**31:
            raise ValueError("Use tiled inference for feature maps above the 32-bit index limit")
        if not raw.is_contiguous(memory_format=torch.channels_last):
            raise ValueError("Expected an NHWC output")
        if skip is not None and (
            skip.shape != shape or not skip.is_contiguous(memory_format=torch.channels_last)
        ):
            raise ValueError("The residual must match the output")
        if descriptor is not None and (
            descriptor.shape != (batch, 2 * self.channels, 1, 1) or not descriptor.is_contiguous()
        ):
            raise ValueError("Invalid affine descriptor")
        result = torch.empty(
            shape,
            dtype=torch.float32 if self.rgb else raw.dtype,
            device=raw.device,
            memory_format=torch.channels_last,
        )
        block = 1024
        precision = {
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
            torch.float32: tl.float32,
        }[raw.dtype]
        finish_projection[(triton.cdiv(raw.numel(), block),)](
            raw,
            self.bias,
            skip,
            descriptor,
            result,
            raw.numel(),
            raw.numel() // batch,
            w,
            self.channels,
            self.scale,
            self.residual,
            self.activate,
            self.rgb,
            precision,
            block,
        )
        return result


class Residual(nn.Module):
    """The 0.25 residual branch in the preview decoder."""

    def __init__(self, block: nn.Module, activate: bool = False) -> None:
        super().__init__()
        if (
            not hasattr(block, "branch")
            or len(block.branch) != 3
            or not isinstance(block.branch[1], nn.SiLU)
        ):
            raise ValueError("Expected a short residual block")
        self.first = Projection(block.branch[0])
        self.second = Projection(block.branch[2], activate=activate, residual=0.25)

    def forward(self, hidden: Tensor) -> Tensor:
        """[B,D,h,w] feature maps to the same shape with an optional terminal SiLU."""
        return self.second(self.first(hidden), skip=hidden)


class FusedPreview(nn.Module):
    """Keep one prediction graph per spatial resolution, with the native global descriptor."""

    def __init__(self, model: Direct, all_layers: bool = True) -> None:
        super().__init__()
        if getattr(model, "kind", None) != "preview":
            raise ValueError("Expected a preview")
        self.context = model.context
        self.footprint = model.footprint
        self.tail_margin = model.tail_margin
        self.native = getattr(model, "native", None)
        if self.native is not None:
            if (
                not isinstance(self.native[-1], nn.PixelShuffle)
                or self.native[-1].upscale_factor != 2
            ):
                raise ValueError("Expected a final 2× native projection")
            self.native = nn.Sequential(
                *self.native[:-2], Projection(self.native[-2], 2, activate=False)
            )
        self.direct = getattr(model, "direct", False)
        self.packed = getattr(model, "packed", False)
        self.stem = Projection(
            model.stem[0], model.stride // 8, activate=all_layers and not len(model.coarse)
        )
        if all_layers:
            self.coarse = nn.Sequential(
                *(
                    Residual(block, i == len(model.coarse) - 1)
                    for i, block in enumerate(model.coarse)
                )
            )
            self.trunk = (
                nn.Identity() if isinstance(model.trunk, nn.SiLU) else Projection(model.trunk[1])
            )
        else:
            self.coarse = model.coarse
            self.trunk = model.trunk
        if self.packed:
            self.output = Projection(model.head[0], 8, activate=False, rgb=True)
            return
        self.middle = Projection(model.upsample[0], 2)
        self.detail = model.detail
        if self.direct:
            self.output = Projection(model.head[0], 4, activate=False, rgb=True)
        else:
            self.fine = Projection(model.upsample[3], 2)
            self.fine_blocks = getattr(model, "fine_blocks", nn.Identity())
            self.output = Projection(model.upsample[6], 2, activate=False, rgb=True)

    def local(self, inputs: Tensor, affine: Tensor, bounds: Center | None = None) -> Tensor:
        """Local [B,C,h,w] codes and global [B,2D,1,1] affine to nominal unit RGB [B,3,H,W]."""
        native = None if self.native is None else self.native(inputs)
        hidden = self.stem(inputs, skip=native, descriptor=affine)
        hidden = self.trunk(self.coarse(hidden))
        if bounds is not None:
            hidden = bounds.crop(hidden, self.tail_margin, 8).contiguous(
                memory_format=torch.channels_last
            )
        if self.packed:
            return self.output(hidden)
        partial = self.detail(self.middle(hidden))
        if self.direct:
            return self.output(partial)
        return self.output(self.fine_blocks(self.fine(partial)))

    def decode(
        self,
        codes: Tensor,
        core: int = 0,
        destination: torch.device | str | None = None,
        *,
        host_state: bool = False,
    ) -> Tensor:
        """Full normalized [B,C,h,w] means to unit-scale [B,3,H,W] FP32 with optional tiled assembly."""
        inputs = codes.to(dtype=self.stem.weight.dtype, memory_format=torch.channels_last)
        if host_state:
            affine = self.context.tiled(inputs, core // self.footprint.stride)
        else:
            affine = self.context(inputs)
        if not core:
            result = self.local(inputs, affine)
            return result if destination is None else result.to(destination)

        def render(region: Tensor, top: int, left: int, center: Center) -> Tensor:
            """[B,C,h,w] regional codes to FP32 unit RGB [B,3,H,W] of the center."""
            values = region.contiguous(memory_format=torch.channels_last)
            if host_state:
                values = values.to(affine.device)
            pixels = self.local(values, affine, center)
            return center.inside(self.tail_margin).crop(pixels)

        return tiled_centers(inputs, render, self.footprint, core, destination)

    def forward(self, codes: Tensor) -> Tensor:
        """Native normalized [B,C,h,w] means to nominal unit-scale RGB [B,3,H,W] FP32."""
        return self.decode(codes)
