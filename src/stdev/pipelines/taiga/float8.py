"""Offline-calibrated E4M3 projections and BF16 residual gates for Taiga inference."""

import math

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.fused_flow import InferenceBlock, frozen_copy, modulate
from stdev.pipelines.taiga.transport import Transport

PROJECTIONS = ("qkv", "attention_output", "feed_forward_input", "feed_forward_output")
MODES = {
    "reference": (),
    "input": PROJECTIONS[::2],
    "output": PROJECTIONS[1::2],
    "all": PROJECTIONS,
}


def multiplier(maximum: float) -> float:
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError(maximum)
    return 2.0 ** math.floor(math.log2(320 / maximum))


@triton.jit
def convert_kernel(
    inputs: tl.tensor,
    output: tl.tensor,
    scale: tl.constexpr,
    size: tl.constexpr,
    block: tl.constexpr,
) -> None:
    offset = tl.program_id(0) * block + tl.arange(0, block)
    x = tl.load(inputs + offset, offset < size, 0).to(tl.float32) * scale
    tl.store(output + offset, tl.maximum(-448.0, tl.minimum(448.0, x)), mask=offset < size)


@triton.jit
def combine_kernel(
    inputs: tl.tensor,
    update: tl.tensor,
    modulation: tl.tensor,
    output: tl.tensor,
    positions: tl.constexpr,
    channels: tl.constexpr,
    part: tl.constexpr,
    block: tl.constexpr,
) -> None:
    index = tl.program_id(0) * block + tl.arange(0, block)
    lane = (index // (positions * channels) * 6 + part) * channels + index % channels
    x = tl.load(inputs + index)
    branch = tl.load(update + index)
    gate = tl.load(modulation + lane)
    change = (branch.to(tl.float32) * gate.to(tl.float32)).to(tl.bfloat16)
    tl.store(output + index, x.to(tl.float32) + change.to(tl.float32))


def add(inputs: Tensor, update: Tensor, modulation: Tensor, part: int) -> Tensor:
    """Add a BF16 update to [B,H,W,C] tokens using the specified gate of [B,6*C].

    Round the product before addition to match the original two BF16 operations.
    """
    batch, h, w, c = inputs.shape
    if not (
        inputs.dtype == update.dtype == modulation.dtype == torch.bfloat16
        and inputs.device == update.device == modulation.device
        and part in (2, 5)
        and inputs.is_contiguous()
        and update.is_contiguous()
        and modulation.is_contiguous()
        and inputs.shape == update.shape
        and modulation.shape == (batch, 6 * c)
        and inputs.numel() % 1024 == 0
    ):
        raise ValueError(inputs.shape)
    result = torch.empty_like(inputs)
    combine_kernel[(inputs.numel() // 1024,)](
        inputs, update, modulation, result, h * w, c, part, 1024, enable_fp_fusion=False
    )
    return result


class Gated(nn.Module):
    """Combine BF16 residual scaling and addition in flow blocks."""

    def __init__(self, block: InferenceBlock) -> None:
        super().__init__()
        self.block = block
        self.shift = block.shift

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        """Condition [B,C] and BF16 tokens [B,H,W,D] to the same token shape."""
        params = self.block.model.modulation(condition)
        x = add(x, self.block.attend(modulate(x, params, 0)), params, 2)
        return add(x, self.block.feed_forward(modulate(x, params, 3)), params, 5)


class Dense(nn.Module):
    """Read immutable E4M3 weights and quantize BF16 activations at a calibrated scale."""

    def __init__(self, layer: nn.Linear, feature: float, weight: float) -> None:
        super().__init__()
        if not all(math.isfinite(x) and x > 0 for x in (feature, weight)):
            raise ValueError("Invalid E4M3 scale")
        if layer.out_features % 16 or layer.in_features % 16:
            raise ValueError("Expected aligned dense projections")
        self.multiplier = feature
        self.register_buffer(
            "matrix",
            ((layer.weight * weight).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous().T),
        )
        self.bias = layer.bias
        self.register_buffer(
            "first", torch.full((1,), 1 / feature, device=layer.weight.device, dtype=torch.float32)
        )
        self.register_buffer(
            "second", torch.full((1,), 1 / weight, device=layer.weight.device, dtype=torch.float32)
        )

    def forward(self, x: Tensor) -> Tensor:
        """Project BF16 [B,H,W,C] to BF16 [B,H,W,D] using E4M3 operands."""
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        quant = torch.empty_like(flat, dtype=torch.float8_e4m3fn)
        convert_kernel[(triton.cdiv(quant.numel(), 2048),)](
            flat, quant, self.multiplier, quant.numel(), 2048
        )
        output = torch._scaled_mm(
            quant,
            self.matrix,
            self.first,
            self.second,
            bias=self.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        return output.view(*x.shape[:-1], output.shape[-1])


def specialize(base: nn.Module, mode: str, scales: dict) -> nn.Module:
    """Build a specialized inference copy, preserving the original BF16 network."""
    if mode not in {*MODES, "gate"}:
        raise ValueError(mode)
    if not isinstance(base, (Transport, Bridge)):
        raise ValueError("Float8 is available for flow predictors only")
    model = frozen_copy(base)
    tower = model.predictor if isinstance(model, Transport) else model
    for i, block in enumerate(tower.blocks):
        if not isinstance(block, InferenceBlock):
            raise ValueError("Start with an accelerated BF16 decoder")
        for key in MODES.get(mode, ()):
            layer = Dense(getattr(block.model, key), *scales[f"{i}_{key}"])
            setattr(block.model, key, layer)
        if isinstance(model, Transport) and mode != "reference":
            tower.blocks[i] = Gated(block)
    return model.eval()


class Peaks:
    """Collect activation maxima without synchronizing after each layer."""

    def __init__(self, layer: nn.Linear) -> None:
        self.activation = torch.zeros((), device=layer.weight.device, dtype=torch.float32)
        self.weight = layer.weight.abs().amax().float()

    def __call__(self, layer: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        """Record the absolute maximum over all [B,H,W,D] inputs to a projection."""
        current = inputs[0].abs().amax().float()
        self.activation.copy_(torch.maximum(self.activation, current))


@torch.inference_mode()
def calibrate(
    model: Bridge | Transport, means: Tensor, *, seed: int = 14303
) -> dict[str, tuple[float, float]]:
    """Fit power-of-two activation and weight scales on clean training means.

    args:
        model: accelerated, frozen BF16 flow decoder on CUDA
        means: normalized finite [N,C,H/s,W/s] training means, H and W multiples of 16
        seed: local seed for the decoder noise field
    returns:
        scales: activation and weight multipliers for each predictor projection
    """
    if not isinstance(model, (Transport, Bridge)):
        raise ValueError("Expected a one-call or multi-call predictor")
    device = next(model.parameters()).device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 9):
        raise ValueError("Use an FP8-capable NVIDIA device")
    if means.ndim != 4 or not means.is_floating_point() or min(means.shape) <= 0:
        raise ValueError("Expected NCHW calibration images")
    if means.shape[1] != model.align.in_channels:
        raise ValueError("Input channel count does not match the encoder")
    height, width = (n * model.stride for n in means.shape[-2:])
    if height % 16 or width % 16:
        raise ValueError("Image height and width must be multiples of 16")
    sample = frozen_copy(model)
    tower = sample.predictor if isinstance(sample, Transport) else sample
    probes = {}
    handles = []
    try:
        for i, block in enumerate(tower.blocks):
            if not isinstance(block, InferenceBlock):
                raise ValueError("Start with an accelerated BF16 decoder")
            for name in PROJECTIONS:
                layer = getattr(block.model, name)
                if not isinstance(layer, nn.Linear) or layer.weight.dtype != torch.bfloat16:
                    raise ValueError("Use original BF16 predictor layers")
                key = f"{i}_{name}"
                probes[key] = Peaks(layer)
                handles.append(layer.register_forward_pre_hook(probes[key]))
        with torch.cuda.device(device):
            generator = torch.Generator(device=device).manual_seed(seed)
            for image in means.split(1):
                noise = torch.randn(
                    1,
                    32,
                    height // 8,
                    width // 8,
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
                sample.decode(image.to(device), noise=noise * sample.noise)
    finally:
        for handle in handles:
            handle.remove()
    maxima = torch.stack(
        [torch.stack([probe.activation, probe.weight]) for probe in probes.values()]
    ).tolist()
    return {k: (multiplier(x), multiplier(w)) for k, (x, w) in zip(probes, maxima, strict=True)}
