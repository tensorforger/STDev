"""CUDA inference kernels for both fixed graphs and large tiled decodes."""

import torch
import triton
import triton.language as tl
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.direct import Direct
from stdev.pipelines.taiga.fused_flow import DTYPE, frozen_copy, optimize, window_attention
from stdev.pipelines.taiga.fused_preview import FusedPreview, Projection
from stdev.pipelines.taiga.replay import CudaDecoder
from stdev.pipelines.taiga.transport import Transport
from stdev.pipelines.vae.decoder import LocalNorm, Pyramid, Residual, Window


@triton.jit
def activated_norm(
    inputs: tl.tensor,
    weight: tl.tensor,
    bias: tl.tensor,
    outputs: tl.tensor,
    channels: tl.constexpr,
    eps: tl.constexpr,
    dtype: tl.constexpr,
    block: tl.constexpr,
    rows: tl.constexpr,
) -> None:
    """Apply channel LayerNorm and SiLU to contiguous NHWC features."""
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    c = tl.arange(0, block)
    valid = c < channels
    indexes = row[:, None] * channels + c[None, :]
    values = tl.load(inputs + indexes, mask=valid[None, :], other=0).to(tl.float32)
    centered = tl.where(valid[None, :], values - tl.sum(values, axis=1)[:, None] / channels, 0.0)
    variance = tl.sum(centered * centered, axis=1) / channels
    scale = tl.load(weight + c, mask=valid, other=0).to(tl.float32)
    offset = tl.load(bias + c, mask=valid, other=0).to(tl.float32)
    normalized = centered * tl.rsqrt(variance[:, None] + eps)
    value = (normalized * scale[None, :] + offset[None, :]).to(dtype).to(tl.float32)
    tl.store(outputs + indexes, value * tl.sigmoid(value), mask=valid[None, :])


class ActivatedNorm(nn.Module):
    """Normalize a subpixel residual's features and apply its pointwise activation."""

    def __init__(self, layer: LocalNorm) -> None:
        super().__init__()
        self.layer = layer

    def forward(self, features: Tensor) -> Tensor:
        """NCHW [B,D,H,W] features to a same-shaped tensor in channels-last layout."""
        values = features.contiguous(memory_format=torch.channels_last)
        b, c, h, w = values.shape
        if self.layer.normalized_shape != (c,) or values.numel() >= 2**31:
            raise ValueError(values.shape)
        rows = 8 if (b * h * w) % 8 == 0 else 1
        result = torch.empty_like(values)
        activated_norm[(b * h * w // rows,)](
            values,
            self.layer.weight,
            self.layer.bias,
            result,
            c,
            self.layer.eps,
            DTYPE[values.dtype],
            triton.next_power_of_2(c),
            rows,
            num_warps=4,
        )
        return result


class FusedWindow(nn.Module):
    """Evaluate zero-padded WiT windows with a single attention operation per head and window."""

    def __init__(self, layer: Window) -> None:
        super().__init__()
        self.layer = layer
        self.shift = layer.shift

    def forward(self, features: Tensor) -> Tensor:
        """[B,D,H,W] hidden map to the same shape. D must be a multiple of 64."""
        layer = self.layer
        b, c, h, w = features.shape
        source = features.movedim(1, -1)
        offset = self.shift
        padded = functional.pad(
            layer.norm(source), (0, 0, offset, (-w - offset) % 8, offset, (-h - offset) % 8)
        )
        height, width = padded.shape[1:3]
        if c % 64 or padded.numel() * 3 >= 2**31:
            raise ValueError(padded.shape)
        qkv = layer.qkv(padded).contiguous()
        attended = torch.empty_like(padded, memory_format=torch.contiguous_format)
        heads = c // 64
        window_attention[(b * height * width // 64 * heads,)](
            qkv,
            None,
            None,
            None,
            attended,
            height,
            width,
            heads,
            0,
            DTYPE[padded.dtype],
            num_warps=4,
        )
        updates = layer.project(attended[:, offset : offset + h, offset : offset + w].contiguous())
        hidden = source + 0.2 * updates
        expanded = layer.expand(hidden)
        mixed = expanded + layer.spatial(expanded.movedim(-1, 1)).movedim(1, -1)
        return (hidden + 0.2 * layer.reduce(mixed)).movedim(-1, 1)


def specialize_windows(renderer: Direct | Pyramid) -> None:
    """Replace the projection, window and residual layers in an inference-only copy."""
    for name, module in list(renderer.named_modules()):
        if isinstance(module, Window):
            renderer.set_submodule(name, FusedWindow(module))
        elif isinstance(module, Residual):
            for index in (0, 3):
                if not isinstance(module.branch[index], LocalNorm) or not isinstance(
                    module.branch[index + 1], nn.SiLU
                ):
                    raise ValueError("Unexpected residual branch")
                module.branch[index] = ActivatedNorm(module.branch[index])
                module.branch[index + 1] = nn.Identity()
        elif isinstance(module, nn.Sequential):
            for index in range(len(module) - 1):
                if isinstance(module[index], nn.Conv2d) and isinstance(
                    module[index + 1], nn.PixelShuffle
                ):
                    module[index] = Projection(
                        module[index], module[index + 1].upscale_factor, activate=False
                    )
                    module[index + 1] = nn.Identity()


@torch.inference_mode()
def specialize(model: Direct | Bridge | Transport) -> Direct | Bridge | Transport | FusedPreview:
    """Make a frozen inference copy, sharing unchanged parameters with the original decoder."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Freeze the decoder before inference specialization")
    if isinstance(model, Direct):
        if model.kind == "preview":
            return FusedPreview(model).eval()
        trained = frozen_copy(model)
        specialize_windows(trained)
        return trained.eval()
    if not isinstance(model, (Bridge, Transport)):
        raise TypeError(type(model))
    large = model.readout == "high"
    result = optimize(
        model, spatial=large, upsample=large, attention=True, depthwise=True, adaptive=True
    )
    if not large:
        specialize_windows(result.rgb)
    return result.eval()


@torch.inference_mode()
def accelerated_model(
    model: Direct | Bridge | Transport,
) -> Direct | Bridge | Transport | FusedPreview:
    """Prepare the optimized BF16 path on the same GPU as the input weights."""
    parameter = next(model.parameters())
    if not parameter.is_cuda or parameter.dtype != torch.bfloat16:
        raise ValueError("Use BF16 CUDA weights")
    with torch.cuda.device(parameter.device):
        return specialize(model)


@torch.inference_mode()
def capture_optimized(
    model: Direct | Bridge | Transport,
    example: Tensor,
    *,
    fused_context: bool = False,
    fused_rgb: bool = False,
) -> CudaDecoder:
    """Prepare one repeated-call graph without changing the original decoder.

    args:
        model: frozen CUDA BF16 inference model, in channels-last layout
        example: FP32 [B,C,H/s,W/s] normalized means on that GPU, H and W multiples of 16
        fused_context: pack the inputs and produce the global descriptor together for Low
        fused_rgb: with fused context, write the RGB output directly from the final convolution
    returns:
        decoder: FP32 NCHW normalized means to owned, unclipped FP32 [B,3,H,W] unit RGB.
            The format and shape of later inputs must match the example.
    """
    if example.device != next(model.parameters()).device:
        raise ValueError("Capture on the device holding the decoder")
    if fused_rgb and not fused_context:
        raise ValueError("Capture fused context when using direct RGB projection")
    trained = accelerated_model(model)
    if fused_context:
        from stdev.pipelines.taiga.fused_context import ContextPreview

        return ContextPreview(trained, fused_rgb=fused_rgb).capture(example)
    return CudaDecoder(
        trained.decode,
        example,
        noise_scale=getattr(trained, "noise", None),
        native_stride=model.stride,
    )
