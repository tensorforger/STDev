"""Fuse a low-resolution preview convolution with its affine, residual or activation."""

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from stdev.pipelines.taiga.fused_preview import Projection
from stdev.pipelines.taiga.fused_rgb import Configuration


@triton.jit
def project(
    inputs: tl.tensor,
    weights: tl.tensor,
    biases: tl.tensor,
    outputs: tl.tensor,
    skip: tl.tensor,
    descriptor: tl.tensor,
    height: tl.constexpr,
    width: tl.constexpr,
    channels: tl.constexpr,
    destinations: tl.constexpr,
    size: tl.constexpr,
    scale: tl.constexpr,
    activate: tl.constexpr,
    residual: tl.constexpr,
    m: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    stages: tl.constexpr,
    dtype: tl.constexpr,
) -> None:
    """Compute a phase-major convolution and apply all following elementwise operations."""
    expanded: tl.constexpr = destinations * scale * scale
    tiles: tl.constexpr = (expanded + n - 1) // n
    steps: tl.constexpr = (channels + k - 1) // k
    frame = tl.program_id(1)
    spatial = tl.program_id(0) // tiles * m + tl.arange(0, m)
    feature = tl.program_id(0) % tiles * n + tl.arange(0, n)
    valid = spatial < height * width
    live = feature < expanded
    y = spatial // width
    x = spatial % width
    result = tl.full((m, n), 0.0, tl.float32)
    for step in tl.range(size * size * steps, num_stages=stages):
        point = step // steps
        channel = step % steps * k + tl.arange(0, k)
        row = y + point // size - size // 2
        col = x + point % size - size // 2
        inside = valid & (row >= 0) & (row < height) & (col >= 0) & (col < width)
        base = ((frame * height + row) * width + col) * channels
        kernel = (feature * (size * size) + point) * channels
        a = tl.load(
            inputs + base[:, None] + channel[None, :],
            mask=inside[:, None] & (channel[None, :] < channels),
            other=0.0,
        )
        b = tl.load(
            weights + kernel[:, None] + channel[None, :],
            mask=live[:, None] & (channel[None, :] < channels),
            other=0.0,
        )
        result = tl.dot(a, tl.trans(b), result, out_dtype=tl.float32)
    group: tl.constexpr = scale * destinations
    row = (frame * height + y[:, None]) * scale + feature[None, :] // group
    offset = (row * width + x[:, None]) * group + feature[None, :] % group
    mask = valid[:, None] & live[None, :]
    bias = tl.load(biases + feature, mask=live, other=0).to(tl.float32)
    value = (result.to(dtype).to(tl.float32) + bias[None, :]).to(dtype).to(tl.float32)
    if skip is not None:
        other = tl.load(skip + offset, mask=mask, other=0.0).to(tl.float32)
        value = (other + residual * value).to(dtype).to(tl.float32)
    if descriptor is not None:
        index = frame * (2 * destinations) + feature % destinations
        scale_factor = tl.load(descriptor + index).to(tl.float32)
        shift = tl.load(descriptor + index + destinations).to(tl.float32)
        gain = (1.0 + scale_factor).to(dtype).to(tl.float32)
        value = (value * gain[None, :] + shift[None, :]).to(dtype).to(tl.float32)
    if activate:
        value = value / (1.0 + tl.exp(-value))
    tl.store(outputs + offset, value, mask=mask)


class Feature(nn.Module):
    """Replace a single preview feature layer with an equivalent fused kernel."""

    def __init__(self, source: Projection, config: Configuration) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("weight", source.weight)
        self.register_buffer("bias", source.bias)
        self.size = self.weight.shape[2]
        if (
            source.rgb
            or config.contiguous
            or self.size not in (3, 5)
            or self.weight.shape[3] != self.size
            or source.padding != (self.size // 2,) * 2
            or source.scale not in (1, 2)
        ):
            raise ValueError("Use a padded feature projection")
        self.scale = source.scale
        self.activate = source.activate
        self.residual = source.residual
        self.channels = source.channels

    def forward(
        self, inputs: Tensor, skip: Tensor | None = None, descriptor: Tensor | None = None
    ) -> Tensor:
        """Input [B,C,h,w], optional skip [B,D,sh,sw] and descriptor [B,2D,1,1] to [B,D,sh,sw]."""
        b, c, h, w = inputs.shape
        cfg = self.config
        s = self.scale
        shape = (b, self.channels, h * s, w * s)
        if (
            self.weight.shape[1] != c
            or min(inputs.shape) < 1
            or b > 65535
            or max(inputs.numel(), b * self.channels * h * w * s * s) >= 2**31
            or any(
                t is not None
                and (
                    t.dtype != self.weight.dtype
                    or t.device != self.weight.device
                    or not t.is_contiguous(memory_format=torch.channels_last)
                )
                for t in (inputs, skip, descriptor)
            )
            or skip is not None
            and skip.shape != shape
            or descriptor is not None
            and descriptor.shape != (b, self.channels * 2, 1, 1)
        ):
            raise ValueError("Use matching channels-last preview tensors")
        output = torch.empty(
            shape, device=inputs.device, dtype=inputs.dtype, memory_format=torch.channels_last
        )
        precision = {
            torch.float32: tl.float32,
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
        }[inputs.dtype]
        grid = triton.cdiv(h * w, cfg.m) * triton.cdiv(self.channels * s * s, cfg.n)
        project[(grid, b)](
            inputs,
            self.weight,
            self.bias,
            output,
            skip,
            descriptor,
            h,
            w,
            c,
            self.channels,
            self.size,
            s,
            self.activate,
            self.residual,
            cfg.m,
            cfg.n,
            cfg.k,
            cfg.stages,
            precision,
            num_warps=cfg.warps,
        )
        return output
