"""Fused window attention, transformer modulation and local RGB operations for Taiga inference."""

import copy
from typing import TypeVar

import torch
import triton
import triton.language as tl
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.flux2.model import TransformerBlock
from stdev.pipelines.taiga.bridge import Bridge, FixedBlock
from stdev.pipelines.taiga.transport import Transport
from stdev.pipelines.vae.model import DecoderSpatialNorm2D, PXSUpsample

DTYPE = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}


@triton.jit
def spatial_activation(
    inputs: tl.tensor,
    weights: tl.tensor,
    offsets: tl.tensor,
    modulation: tl.tensor,
    outputs: tl.tensor,
    size: tl.constexpr,
    channels: tl.constexpr,
    width: tl.constexpr,
    scale: tl.constexpr,
    dtype: tl.constexpr,
    block: tl.constexpr,
) -> None:
    """Apply channel affine, coarse modulation and SiLU with intermediate dtype rounding."""
    index = tl.program_id(0) * block + tl.arange(0, block)
    channel = index % channels
    pixel = index // channels
    live = index < size
    position = (
        (pixel // width // scale) * (width // scale) + (pixel % width) // scale
    ) * 2 * channels + channel
    x = tl.load(inputs + index, mask=live, other=0).to(tl.float32)
    a = tl.load(weights + channel).to(tl.float32)
    b = tl.load(offsets + channel).to(tl.float32)
    gain = tl.load(modulation + position, mask=live, other=0).to(tl.float32)
    shift = tl.load(modulation + position + channels, mask=live, other=0).to(tl.float32)
    affine = (x * a + b).to(dtype).to(tl.float32)
    out = (affine * gain + shift).to(dtype).to(tl.float32)
    tl.store(outputs + index, out * tl.sigmoid(out), mask=live)


class Spatial(nn.Module):
    """Spatial affine and activation, reusing the same 1×1 convolution on the latent grid."""

    requires_zq = True

    def __init__(self, layer: DecoderSpatialNorm2D) -> None:
        super().__init__()
        for key in ("weight", "bias"):
            joined = torch.cat(
                [getattr(layer.conv_y, key), getattr(layer.conv_b, key)], dim=0
            ).detach()
            if key == "weight":
                joined = joined.contiguous(memory_format=torch.channels_last)
            self.register_buffer(key, joined)
            self.register_buffer("norm_" + key, getattr(layer.norm_layer, key).detach())

    def forward(self, features: Tensor, zq: Tensor) -> Tensor:
        """BF16 NHWC-contiguous NCHW activations [B,C,H,W] and raw codes [B,D,H/s,W/s] to activated maps."""
        batch, channels, height, width = features.shape
        scale = height // zq.shape[2]
        if (height, width) != (zq.shape[2] * scale, zq.shape[3] * scale) or scale not in (
            1,
            2,
            4,
            8,
        ):
            raise ValueError((features.shape, zq.shape))
        if features.numel() >= 2**31 or zq.numel() >= 2**31:
            raise ValueError("Use tiled inference for large feature maps")
        value = features.contiguous(memory_format=torch.channels_last)
        affine = functional.conv2d(zq, self.weight, self.bias).contiguous(
            memory_format=torch.channels_last
        )
        if affine.shape[:2] != (batch, 2 * channels):
            raise ValueError(affine.shape)
        result = torch.empty_like(value)
        size = value.numel()
        block = 1024
        spatial_activation[(triton.cdiv(size, block),)](
            value,
            self.norm_weight,
            self.norm_bias,
            affine,
            result,
            size,
            channels,
            width,
            scale,
            DTYPE[value.dtype],
            block,
        )
        return result


@torch.no_grad()
def transposed(layer: PXSUpsample) -> nn.ConvTranspose2d:
    """Replace nearest resize, 3×3 convolution, residual and 1×1 projection with a stride-two synthesis filter."""
    spatial, linear = layer.spatial_conv, layer.linear
    if spatial.padding_mode != "zeros" or spatial.padding != (1, 1) or spatial.groups != 1:
        raise ValueError("Expected a zero-padded dense filter")
    channels = spatial.in_channels
    device = spatial.weight.device
    after = linear.weight.float().reshape(channels, channels)
    bias = linear.bias.float() + after @ spatial.bias.float()
    weight = spatial.weight.float().clone()
    weight[:, :, 1, 1].add_(torch.eye(channels, device=device))
    combined = (after @ weight.flatten(1)).reshape_as(weight)
    filters = weight.new_zeros((channels, channels, 4, 4))
    for i in range(2):
        for j in range(2):
            filters[:, :, i : i + 3, j : j + 3] += combined.flip((2, 3))
    result = nn.ConvTranspose2d(
        channels, channels, 4, stride=2, padding=1, device="meta", dtype=spatial.weight.dtype
    )
    result.weight = nn.Parameter(
        filters.transpose(0, 1).to(spatial.weight.dtype), requires_grad=False
    )
    result.bias = nn.Parameter(bias.to(spatial.weight.dtype), requires_grad=False)
    return result.requires_grad_(False).eval().to(memory_format=torch.channels_last)


@triton.jit
def window_attention(
    qkv: tl.tensor,
    query_weight: tl.tensor,
    key_weight: tl.tensor,
    relative: tl.tensor,
    result: tl.tensor,
    height: tl.constexpr,
    width: tl.constexpr,
    heads: tl.constexpr,
    shift: tl.constexpr,
    dtype: tl.constexpr,
) -> None:
    """Normalize QK and process one shifted 8×8 window of one 64-channel head."""
    index = tl.program_id(0)
    head = index % heads
    window = index // heads
    positions = tl.arange(0, 64)
    cols = tl.arange(0, 64)
    if height % 8 or width % 8:
        rows: tl.constexpr = (height + shift + 7) // 8
        columns: tl.constexpr = (width + shift + 7) // 8
        frame = window // (rows * columns)
        yi = (window // columns % rows) * 8 + positions // 8 - shift
        xi = (window % columns) * 8 + positions % 8 - shift
        valid = (yi >= 0) & (yi < height) & (xi >= 0) & (xi < width)
        locations = tl.where(valid, (frame * height + yi) * width + xi, 0)
    else:
        top = (window // (width // 8)) * 8
        left = (window % (width // 8)) * 8
        yi = top % height + positions // 8 + shift
        xi = left + positions % 8 + shift
        locations = (top // height * height + yi % height) * width + xi % width
    offsets = (locations[:, None] * 3 * heads + head) * 64 + cols[None, :]
    q = tl.load(qkv + offsets).to(tl.float32)
    k = tl.load(qkv + offsets + heads * 64).to(tl.float32)
    if relative is None:
        q = q * tl.rsqrt(tl.sum(q * q, axis=1)[:, None] / 64.0 + 1.1920928955078125e-7)
        k = k * tl.rsqrt(tl.sum(k * k, axis=1)[:, None] / 64.0 + 1.1920928955078125e-7)
    else:
        qscale = tl.load(query_weight + cols).to(tl.float32)
        kscale = tl.load(key_weight + cols).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=1)[:, None] / 64.0 + 1e-6) * qscale[None, :]
        k = k * tl.rsqrt(tl.sum(k * k, axis=1)[:, None] / 64.0 + 1e-6) * kscale[None, :]
    logits = tl.dot(q.to(dtype), tl.trans(k.to(dtype)), input_precision="ieee") * 0.125
    if relative is not None:
        bias = tl.load(relative + (head * 64 + positions[:, None]) * 64 + positions[None, :]).to(
            tl.float32
        )
        logits = logits + bias
    if height % 8 or width % 8:
        logits = tl.where(valid[None, :], logits, -float("inf"))
    elif shift:
        flags = (yi // height) * 2 + xi // width
        logits = tl.where(flags[:, None] == flags[None, :], logits, -float("inf"))
    exp = tl.exp(logits - tl.max(logits, axis=1)[:, None])
    probability = exp / tl.sum(exp, axis=1)[:, None]
    v = tl.load(qkv + offsets + 2 * heads * 64)
    out = tl.dot(probability.to(dtype), v, input_precision="ieee")
    destination = result + (locations[:, None] * heads + head) * 64 + cols[None, :]
    if height % 8 or width % 8:
        tl.store(destination, out, mask=valid[:, None])
    else:
        tl.store(destination, out)


@triton.jit
def depth_gelu(
    inputs: tl.tensor,
    weight: tl.tensor,
    bias: tl.tensor,
    outputs: tl.tensor,
    height: tl.constexpr,
    width: tl.constexpr,
    channels: tl.constexpr,
    dtype: tl.constexpr,
    pixels: tl.constexpr,
    block: tl.constexpr,
) -> None:
    """Dense NHWC hidden maps, independent 3×3 channels and approximate GELU."""
    pid = tl.program_id(0)
    lane = pid % (channels // block) * block + tl.arange(0, block)
    pos = (pid // (channels // block)) * pixels + tl.arange(0, pixels)
    y = pos // width % height
    x = pos % width
    index = pos[:, None] * channels + lane[None, :]
    accum = tl.full((pixels, block), 0, tl.float32)
    for i in tl.static_range(3):
        for j in tl.static_range(3):
            live = (y + i - 1 >= 0) & (y + i - 1 < height) & (x + j - 1 >= 0) & (x + j - 1 < width)
            a = tl.load(
                inputs + index + ((i - 1) * width + (j - 1)) * channels, mask=live[:, None], other=0
            ).to(tl.float32)
            b = tl.load(weight + (i * 3 + j) * channels + lane).to(tl.float32)
            accum = accum + a * b[None, :]
    offsets = tl.load(bias + lane).to(tl.float32)
    value = (accum + offsets[None, :]).to(dtype).to(tl.float32)
    scaled = 1.59576912160573 * value * (1.0 + 0.044715 * value * value)
    tl.store(outputs + index, value * tl.sigmoid(scaled))


@triton.jit
def conditional_norm(
    inputs: tl.tensor,
    modulation: tl.tensor,
    outputs: tl.tensor,
    positions: tl.constexpr,
    channels: tl.constexpr,
    part: tl.constexpr,
    dtype: tl.constexpr,
    block: tl.constexpr,
    rows: tl.constexpr,
) -> None:
    """Compute calibrated layer normalization and both affine terms before a transformer branch."""
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    c = tl.arange(0, block)
    valid = c < channels
    indexes = row[:, None] * channels + c[None, :]
    offset = (row[:, None] // positions * 6 + part) * channels + c[None, :]
    values = tl.load(inputs + indexes, mask=valid[None, :], other=0).to(tl.float32)
    mean = tl.sum(values, axis=1) / channels
    centered = tl.where(valid[None, :], values - mean[:, None], 0.0)
    variance = tl.sum(centered * centered, axis=1) / channels
    normalized = (centered * tl.rsqrt(variance[:, None] + 1e-6)).to(dtype).to(tl.float32)
    a = tl.load(modulation + offset, mask=valid[None, :], other=0).to(tl.float32)
    b = tl.load(modulation + offset + channels, mask=valid[None, :], other=0).to(tl.float32)
    gain = (1.0 + b).to(dtype).to(tl.float32)
    result = (normalized * gain).to(dtype).to(tl.float32) + a
    tl.store(outputs + indexes, result, mask=valid[None, :])


def modulate(x: Tensor, condition: Tensor, part: int) -> Tensor:
    """Normalize contiguous [B,H,W,D] and apply [B,6D] offsets and scales, returning [B,H,W,D]."""
    n, h, w, c = x.shape
    if (
        h * w % 4
        or condition.shape != (n, 6 * c)
        or not condition.is_contiguous()
        or part not in (0, 3)
    ):
        raise ValueError((x.shape, condition.shape, part))
    result = torch.empty_like(x, memory_format=torch.contiguous_format)
    rows = 4
    conditional_norm[(n * h * w // rows,)](
        x.contiguous(),
        condition,
        result,
        h * w,
        c,
        part,
        DTYPE[x.dtype],
        triton.next_power_of_2(c),
        rows,
        num_warps=4,
    )
    return result


class InferenceBlock(nn.Module):
    """Keep projections and residuals, specializing 8×8 attention and the depthwise MLP."""

    def __init__(
        self,
        model: TransformerBlock,
        attention: bool = True,
        depthwise: bool = False,
        adaptive: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.shift = model.shift
        self.fixed = isinstance(model, FixedBlock)
        self.attention = attention
        self.depthwise = depthwise
        self.adaptive = adaptive
        if model.head_dim != 64 or model.shift not in (0, 4):
            raise ValueError((model.head_dim, model.shift))
        self.register_buffer(
            "bias", model.relative_bias[:, model.relative_index].detach().contiguous()
        )
        if depthwise:
            weight = model.feed_forward_conv.weight.detach().flatten(1).T.contiguous()
            self.register_buffer("weight", weight)

    def attend(self, x: Tensor) -> Tensor:
        """[B,h,w,D] tokens to attended [B,h,w,D] tokens without materializing windows."""
        if not self.attention:
            return self.model._attention(x)
        b, h, w, c = x.shape
        m = self.model
        if c != 64 * m.heads:
            raise ValueError(x.shape)
        if x.numel() * 3 >= 2**31:
            raise ValueError("Use tiled inference for large attention maps")
        qkv = m.qkv(x).contiguous()
        result = torch.empty_like(x, memory_format=torch.contiguous_format)
        count = h * w // 64
        if h % 8 or w % 8:
            count = ((h + self.shift + 7) // 8) * ((w + self.shift + 7) // 8)
        window_attention[(b * count * m.heads,)](
            qkv,
            m.query_norm.weight,
            m.key_norm.weight,
            self.bias,
            result,
            h,
            w,
            m.heads,
            self.shift,
            DTYPE[x.dtype],
            num_warps=4,
        )
        return m.attention_output(result)

    def feed_forward(self, x: Tensor) -> Tensor:
        """[B,h,w,D] to depthwise feed-forward output of the same shape."""
        if not self.depthwise:
            return self.model._feed_forward(x)
        m = self.model
        value = m.feed_forward_input(x).contiguous()
        batch, height, width, channels = value.shape
        result = torch.empty_like(value)
        if channels % 128 or height * width % 4 or value.numel() >= 2**31:
            raise ValueError(value.shape)
        positions = 4 if height * width % 8 else 8
        depth_gelu[(batch * height * width // positions * (channels // 128),)](
            value,
            self.weight,
            m.feed_forward_conv.bias,
            result,
            height,
            width,
            channels,
            DTYPE[value.dtype],
            positions,
            128,
            num_warps=4,
        )
        return m.feed_forward_output(result)

    def forward(self, x: Tensor, condition: Tensor | None = None) -> Tensor:
        """Inference on [B,H,W,D] tokens and optional per-image modulation [B,K]."""
        m = self.model
        if self.fixed:
            x = x + self.attend(m.first(x))
            return x + self.feed_forward(m.second(x))
        modulation = m.modulation(condition)
        a, b, c, d, e, f = modulation[:, None, None, :].chunk(6, dim=-1)
        if self.adaptive:
            x = x + c * self.attend(modulate(x, modulation, 0))
            return x + f * self.feed_forward(modulate(x, modulation, 3))
        x = x + c * self.attend(m.norm(x) * (1 + b) + a)
        return x + f * self.feed_forward(m.norm(x) * (1 + e) + d)


FrozenModel = TypeVar("FrozenModel", bound=nn.Module)


def frozen_copy(model: FrozenModel) -> FrozenModel:
    """Copy the layer hierarchy while sharing immutable weights and buffers."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Use a frozen evaluation model")
    tensors = (*model.parameters(), *model.buffers())
    return copy.deepcopy(model, {id(parameter): parameter for parameter in tensors})


def optimize(
    model: Transport | Bridge,
    spatial: bool = True,
    upsample: bool = False,
    attention: bool = True,
    depthwise: bool = False,
    adaptive: bool = False,
) -> Transport | Bridge:
    """Specialize a frozen decoder without changing its original eager or tiled renderer."""
    output = frozen_copy(model)
    if spatial or upsample:
        if output.readout != "high":
            raise ValueError("Spatial and upsampling fusion need the High readout")
        for stage in output.rgb.up:
            if spatial:
                for layer in stage.block:
                    layer.norm1 = Spatial(layer.norm1)
                    layer.norm2 = Spatial(layer.norm2)
                    layer.nonlinearity = nn.Identity()
            if upsample and hasattr(stage, "upsample"):
                stage.upsample = transposed(stage.upsample)
        if spatial:
            output.rgb.norm_out = Spatial(output.rgb.norm_out)
            output.rgb.nonlinearity = nn.Identity()
    if attention or depthwise or adaptive:
        tower = output.predictor if isinstance(output, Transport) else output
        tower.blocks = nn.ModuleList(
            InferenceBlock(layer, attention, depthwise, adaptive) for layer in tower.blocks
        )
    return output
