"""Fuse 3×3 convolutions with subpixel SiLU or the final FP32 RGB conversion."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from stdev.pipelines.taiga.fused_preview import Projection


@triton.jit
def emit(
    features: tl.tensor,
    kernels: tl.tensor,
    bias: tl.tensor,
    output: tl.tensor,
    height: tl.constexpr,
    width: tl.constexpr,
    channels: tl.constexpr,
    scale: tl.constexpr,
    m: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    stages: tl.constexpr,
    precision: tl.constexpr,
    contiguous: tl.constexpr,
    destinations: tl.constexpr,
) -> None:
    """Map NHWC features to scaled RGB or NHWC hidden features without an intermediate frame."""
    expanded: tl.constexpr = destinations * scale * scale
    taps: tl.constexpr = (channels + k - 1) // k
    parts: tl.constexpr = (expanded + n - 1) // n
    frame = tl.program_id(1)
    site = tl.program_id(0) // parts * m + tl.arange(0, m)
    phase = tl.program_id(0) % parts * n + tl.arange(0, n)
    inside = site < height * width
    valid = phase < expanded
    y = site // width
    x = site % width
    offsets = frame * channels * height * width
    total = tl.full((m, n), 0.0, tl.float32)
    for step in tl.range(9 * taps, num_stages=stages):
        rem = step // taps
        channel = step % taps * k + tl.arange(0, k)
        fx = x + rem % 3 - 1
        fy = y + rem // 3 - 1
        live = inside & (fy >= 0) & (fy < height) & (fx >= 0) & (fx < width)
        at = (fy * width + fx) * channels
        a = tl.load(
            features + offsets + at[:, None] + channel[None, :],
            mask=live[:, None] & (channel[None, :] < channels),
            other=0.0,
        )
        b = tl.load(
            kernels + ((phase[:, None] * 9 + rem) * channels + channel[None, :]),
            mask=valid[:, None] & (channel[None, :] < channels),
            other=0.0,
        )
        total = tl.dot(a, tl.trans(b), total, out_dtype=tl.float32)
    intercept = tl.load(bias + phase, mask=valid, other=0.0).to(tl.float32)
    prediction = (
        (total.to(precision).to(tl.float32) + intercept[None, :]).to(precision).to(tl.float32)
    )
    if destinations == 3:
        values = prediction * 0.5 + 0.5
    else:
        values = prediction / (1.0 + tl.exp(-prediction))
    if contiguous:
        index = (frame * 3 + phase[None, :] // (scale * scale)) * (height * width * scale * scale)
        row = y[:, None] * scale + phase[None, :] // scale % scale
        position = index + row * (width * scale) + x[:, None] * scale + phase[None, :] % scale
    else:
        group: tl.constexpr = scale * destinations
        row = (frame * height + y[:, None]) * scale + phase[None, :] // group
        position = row * (width * group) + x[:, None] * group + phase[None, :] % group
    tl.store(output + position, values, mask=inside[:, None] & valid[None, :])


@dataclass(frozen=True)
class Configuration:
    """Rows, output and input channel tiles followed by software pipelining options."""

    m: int
    n: int
    k: int
    stages: int
    warps: int
    contiguous: bool


class Output(nn.Module):
    """Keep the rounding of the two original BF16 operations while fusing the final 3×3 and shuffle."""

    def __init__(self, source: Projection, config: Configuration) -> None:
        super().__init__()
        rgb = source.rgb and source.channels == 3 and not source.activate
        hidden = (
            not source.rgb and source.channels != 3 and source.activate and not config.contiguous
        )
        if not (rgb or hidden) or source.weight.shape[-2:] != (3, 3) or source.padding != (1, 1):
            raise ValueError("Expected a padded 3×3 RGB or channels-last SiLU projection")
        self.destinations = source.channels
        self.scale = source.scale
        self.config = config
        self.channels = source.weight.shape[1]
        weight = source.weight
        offsets = source.bias
        if config.contiguous:
            order = torch.arange(weight.shape[0], device=weight.device).reshape(-1, 3).T.flatten()
            weight = weight[order]
            offsets = offsets[order]
        self.register_buffer("weight", weight.contiguous(memory_format=torch.channels_last))
        self.register_buffer("bias", offsets.contiguous())

    def forward(self, inputs: Tensor) -> Tensor:
        """Channels-last [B,C,H,W] to [B,D,H*s,W*s] features or unit FP32 RGB for D=3."""
        batch, channels, height, width = inputs.shape
        if (
            channels != self.channels
            or inputs.dtype != self.weight.dtype
            or inputs.device != self.weight.device
            or min(inputs.shape) < 1
            or batch > 65535
            or not inputs.is_contiguous(memory_format=torch.channels_last)
        ):
            raise ValueError("Expected NHWC input with matching precision")
        scale = self.scale
        config = self.config
        precision = {
            torch.float32: tl.float32,
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
        }[inputs.dtype]
        expanded = self.destinations * scale**2
        shape = (batch, self.destinations, height * scale, width * scale)
        if max(inputs.numel(), batch * expanded * height * width) >= 2**31:
            raise ValueError("Use a smaller output")
        output = torch.empty(
            shape,
            device=inputs.device,
            dtype=torch.float32 if self.destinations == 3 else inputs.dtype,
            memory_format=torch.contiguous_format if config.contiguous else torch.channels_last,
        )
        grid = triton.cdiv(height * width, config.m) * triton.cdiv(expanded, config.n)
        emit[(grid, batch)](
            inputs,
            self.weight,
            self.bias,
            output,
            height,
            width,
            channels,
            scale,
            config.m,
            config.n,
            config.k,
            config.stages,
            precision,
            config.contiguous,
            self.destinations,
            num_warps=config.warps,
        )
        return output


def projection(layer: Projection) -> Output:
    """Choose geometry from training-set timing at the three supported output scales."""
    width = layer.weight.shape[1]
    if layer.scale == 2:
        config = Configuration(256, 16, 32, 3, 4, False)
    elif layer.scale == 4:
        if width in (16, 32):
            config = Configuration(128, 64, width, 4, 4, False)
        elif width >= 96:
            config = Configuration(128, 64, 32, 3, 4, False)
        else:
            config = Configuration(64, 64, 64, 3, 4, False)
    elif layer.scale == 8:
        config = Configuration(64, 64, 64, 3, 4, True)
    else:
        raise ValueError("Expected a 2×, 4× or 8× subpixel output")
    return Output(layer, config).eval()
