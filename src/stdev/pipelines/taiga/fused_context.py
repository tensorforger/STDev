"""Form a channels-last input and the full-frame affine from the same read of native means."""

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from stdev.pipelines.taiga.direct import Descriptor
from stdev.pipelines.taiga.fused_preview import FusedPreview
from stdev.pipelines.taiga.replay import CudaDecoder


@triton.jit
def pack_and_project(
    source: tl.tensor,
    weight: tl.tensor,
    bias: tl.tensor,
    converted: tl.tensor,
    summaries: tl.tensor,
    height: tl.constexpr,
    width: tl.constexpr,
    channels: tl.constexpr,
    scale: tl.constexpr,
    hidden: tl.constexpr,
    block: tl.constexpr,
    depth: tl.constexpr,
    precision: tl.constexpr,
) -> None:
    """Use the stride-16 projection as a matrix multiply on each group of native cells."""
    group = tl.program_id(0)
    frame = tl.program_id(1)
    sites: tl.constexpr = height * width // (scale * scale)
    phase = tl.arange(0, depth)
    location = group * block + tl.arange(0, block)
    channel = phase // (scale * scale)
    row = location[None, :] // (width // scale) * scale + (phase[:, None] // scale) % scale
    column = location[None, :] % (width // scale) * scale + phase[:, None] % scale
    spatial = row * width + column
    source_offsets = (frame * channels + channel[:, None]) * height * width + spatial
    live = (channel[:, None] < channels) & (location[None, :] < sites)
    x = tl.load(source + source_offsets, mask=live, other=0).to(precision)
    destination = (frame * height * width + spatial) * channels + channel[:, None]
    tl.store(converted + destination, x, mask=live)
    feature = tl.arange(0, hidden)
    parameter = feature[:, None] * channels * scale * scale + phase[None, :]
    w = tl.load(weight + parameter, mask=phase[None, :] < channels * scale * scale, other=0).to(
        precision
    )
    values = tl.dot(tl.trans(x), tl.trans(w), out_dtype=tl.float32)
    values = values.to(precision).to(tl.float32)
    offsets = tl.load(bias + feature).to(tl.float32)
    response = (values + offsets[None, :]).to(precision).to(tl.float32)
    active = (response * tl.sigmoid(response)).to(precision).to(tl.float32)
    reduced = tl.sum(tl.where(location[:, None] < sites, active, 0.0), axis=0)
    tl.store(summaries + (frame * tl.num_programs(0) + group) * hidden + feature, reduced)


@triton.jit
def normalized_reduce(
    values: tl.tensor,
    pooled: tl.tensor,
    chunks: tl.constexpr,
    hidden: tl.constexpr,
    total: tl.constexpr,
    rows: tl.constexpr,
    columns: tl.constexpr,
) -> None:
    """Finish the exact spatial mean in FP32 before the two small linear projections."""
    frame = tl.program_id(1)
    r = tl.arange(0, rows)
    c = tl.program_id(0) * columns + tl.arange(0, columns)
    x = tl.load(
        values + (frame * chunks + r[:, None]) * hidden + c[None, :],
        mask=r[:, None] < chunks,
        other=0.0,
    )
    tl.store(pooled + frame * hidden + c, tl.sum(x, axis=0) / total)


@triton.jit
def vector_product(
    features: tl.tensor,
    weights: tl.tensor,
    bias: tl.tensor,
    result: tl.tensor,
    inputs: tl.constexpr,
    outputs: tl.constexpr,
    precision: tl.constexpr,
    activate: tl.constexpr,
    columns: tl.constexpr,
) -> None:
    """Apply a learned affine transform to one descriptor per image."""
    frame = tl.program_id(1)
    x = tl.arange(0, inputs)
    y = tl.program_id(0) * columns + tl.arange(0, columns)
    vector = tl.load(features + frame * inputs + x).to(tl.float32)
    offsets = tl.load(bias + y).to(tl.float32)
    matrix = tl.load(weights + y[:, None] * inputs + x[None, :]).to(tl.float32)
    z = (tl.sum(matrix * vector[None, :], axis=1) + offsets).to(precision)
    if activate:
        a = z.to(tl.float32)
        tl.store(result + frame * outputs + y, a * tl.sigmoid(a))
    else:
        tl.store(result + frame * outputs + y, z)


def linear(features: Tensor, layer: nn.Linear, activate: bool) -> Tensor:
    """Contiguous BF16 [B,D] descriptors to transformed [B,C] vectors on the same device."""
    n, d = features.shape
    c = layer.out_features
    if d not in (128, 256) or c % 4 or not layer.weight.is_contiguous():
        raise ValueError((features.shape, layer.weight.shape))
    out = features.new_empty((n, c))
    vector_product[(c // 4, n)](
        features,
        layer.weight,
        layer.bias,
        out,
        d,
        c,
        tl.bfloat16 if features.dtype == torch.bfloat16 else tl.float16,
        activate,
        4,
        num_warps=2,
    )
    return out


def project(
    codes: Tensor,
    context: Descriptor,
) -> tuple[Tensor, Tensor]:
    """Contiguous NCHW FP32 [B,C,h,w] codes to NHWC-strided codes and [B,2D,1,1] affine."""
    n, c, h, w = codes.shape
    block = 16
    convolution = context.reduce[1]
    scale = 2 if isinstance(context.reduce[0], nn.PixelUnshuffle) else 1
    precision = tl.bfloat16 if convolution.weight.dtype == torch.bfloat16 else tl.float16
    d = convolution.out_channels
    if (
        codes.device != convolution.weight.device
        or codes.dtype != torch.float32
        or convolution.weight.dtype not in (torch.bfloat16, torch.float16)
        or min(n, c, h, w) < 1
        or n > 65535
        or convolution.in_channels > 128
        or convolution.in_channels != scale * scale * c
        or not codes.is_contiguous()
        or h % scale
        or w % scale
        or d != 128
        or convolution.kernel_size != (1, 1)
        or not convolution.weight.is_contiguous()
        or codes.numel() >= 2**31
    ):
        raise ValueError((codes.shape, scale, d))
    sites = h * w // (scale * scale)
    chunks = triton.cdiv(sites, block)
    if triton.next_power_of_2(chunks) > 4096 or n * chunks * d >= 2**31:
        raise ValueError("Use the tiled decoder above 65,536 context sites")
    output = torch.empty_like(
        codes, dtype=convolution.weight.dtype, memory_format=torch.channels_last
    )
    sums = codes.new_empty((n, chunks, d))
    pooled = output.new_empty((n, d))
    pack_and_project[(chunks, n)](
        codes,
        convolution.weight,
        convolution.bias,
        output,
        sums,
        h,
        w,
        c,
        scale,
        d,
        block,
        max(16, triton.next_power_of_2(c * scale**2)),
        precision,
        num_warps=4,
    )
    cols = 8 if chunks <= 1024 else 4
    normalized_reduce[(d // cols, n)](
        sums, pooled, chunks, d, sites, triton.next_power_of_2(chunks), cols, num_warps=2
    )
    intermediate = linear(pooled, context.project[0], True)
    affine = linear(intermediate, context.project[2], False)
    return output, affine[:, :, None, None]


class ContextPreview(nn.Module):
    """Compute global context while converting the full-frame input for the preview kernels."""

    def __init__(self, renderer: FusedPreview, *, fused_rgb: bool = False) -> None:
        super().__init__()
        if not isinstance(renderer, FusedPreview):
            raise ValueError("Fused context is available for direct Low previews")
        if fused_rgb:
            from stdev.pipelines.taiga.fused_flow import frozen_copy
            from stdev.pipelines.taiga.fused_rgb import projection

            renderer = frozen_copy(renderer)
            renderer.output = projection(renderer.output)
        self.renderer = renderer
        self.fused_rgb = fused_rgb

    def forward(self, codes: Tensor) -> Tensor:
        """Contiguous [B,C,h,w] normalized FP32 native means to FP32 unit RGB [B,3,H,W]."""
        inputs, descriptor = project(codes, self.renderer.context)
        return self.renderer.local(inputs, descriptor)

    def capture(self, example: Tensor) -> CudaDecoder:
        """Capture for FP32 [B,C,H/s,W/s] inputs and independently owned RGB output."""
        if self.fused_rgb:
            return self.capture_projection(example)
        return CudaDecoder(self, example)

    def capture_projection(self, example: Tensor) -> CudaDecoder:
        """Capture [B,C,h,w] normalized CUDA means up to the final fresh RGB allocation."""
        from stdev.pipelines.taiga.fused_flow import frozen_copy
        from stdev.pipelines.taiga.fused_rgb import Output

        if not isinstance(self.renderer.output, Output):
            raise ValueError("Use the fused RGB output kernel")
        prefix = frozen_copy(self.renderer)
        output = prefix.output
        prefix.output = nn.Identity()
        return CudaDecoder(ContextPreview(prefix), example, final_projection=output)
