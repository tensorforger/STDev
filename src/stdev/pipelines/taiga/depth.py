"""Calibrate shallower flow predictors by matching integrated residuals on clean training means."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from stdev.pipelines.taiga.transport import Transport


@dataclass(frozen=True)
class Sample:
    """Stride-eight conditioning and a matched draw on a local region of a larger image."""

    base: Tensor
    shared: Tensor
    noise: Tensor
    target: Tensor


def select_blocks(state: dict[str, Tensor], indices: list[int]) -> dict[str, Tensor]:
    """Retain a subsequence of complete predictor blocks, preserving the window phase at every depth."""
    prefix = "predictor.blocks."
    before = {int(key.split(".")[2]) for key in state if key.startswith(prefix)}
    if (
        not before
        or before != set(range(len(before)))
        or len(indices) < 2
        or len(indices) % 2
        or sorted(set(indices)) != indices
        or any(i not in before or i % 2 != j % 2 for j, i in enumerate(indices))
    ):
        raise ValueError(f"Invalid block sequence {indices}")
    order = {index: position for position, index in enumerate(indices)}
    result = {}
    for key, weight in state.items():
        if key.startswith(prefix):
            index, field = key.removeprefix(prefix).split(".", 1)
            if int(index) not in order:
                continue
            key = f"{prefix}{order[int(index)]}.{field}"
        result[key] = weight
    return result


def open_medium(model: Transport, state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Expand the two WiT input maps [D,32,1,1] with zero columns for a native skip connection."""
    if not model.native_skip or model.readout != "medium":
        raise ValueError("Use the Medium WiT with a native skip")
    expanded = state.copy()
    target = model.state_dict()
    for key in ("rgb.0.weight", "rgb.condition.weight"):
        parent = state[key]
        if parent.shape == target[key].shape:
            continue
        if parent.shape[1] != 32 or target[key].shape[1] != 32 + model.align.in_channels:
            raise ValueError((key, parent.shape, target[key].shape))
        values = parent.new_zeros(target[key].shape)
        values[:, :32].copy_(parent)
        expanded[key] = values
    return expanded


def sample(model: Transport, frames: Tensor, size: int, random: torch.Generator) -> Sample:
    """Create one batch of matched predictor outputs at the native stride.

    args:
        model: frozen flow with registered normalization and a Gaussian sampler
        frames: [B,C,H/s,W/s] floating normalized native means, entire training frames
        size: extent in RGB pixels of the square region used for trajectory matching
        random: generator on the model device
    returns:
        sample: base, noise and raw target [B,32,size/8,size/8] plus shared [B,D,size/8,size/8]
    """
    height, width = (d * model.stride for d in frames.shape[2:])
    if size % 64 or size < 64 or size > min(height, width):
        raise ValueError((frames.shape, size))
    top, left = ((d - size) // 128 * 64 for d in (height, width))
    device = model.align.weight.device
    frame = frames.to(
        device=device, dtype=model.align.weight.dtype, memory_format=torch.channels_last
    )
    grid = model.context(frame)[
        :, :, top // 16 : (top + size) // 16, left // 16 : (left + size) // 16
    ]
    base = model.base(frame)[
        :, :, top // 8 : (top + size) // 8, left // 8 : (left + size) // 8
    ].contiguous(memory_format=torch.channels_last)
    shared = model.guidance(grid.contiguous(memory_format=torch.channels_last))
    noise = torch.randn(base.shape, device=device, generator=random) * model.noise
    return Sample(base, shared, noise, model.sample(base, shared, noise))


def distance(model: Transport, examples: list[Sample]) -> float:
    """Measure RMS deviation from the intact predictor in standardized residual coordinates."""
    scale = (model.std.float() * model.scale.float()).clamp_min(1e-8)
    errors = []
    for example in examples:
        output = model.sample(example.base, example.shared, example.noise)
        errors.append(((output - example.target) / scale).square().mean((1, 2, 3)))
    return torch.cat(errors).mean().sqrt().item()


@torch.inference_mode()
def calibrate(
    model: Transport, frames: Tensor, fit: int, minimum: int, size: int, batch: int, seed: int
) -> list[dict]:
    """Choose adjacent block pairs for removal using fixed matched Gaussian draws.

    args:
        model: frozen decoder with a variable-time predictor
        frames: [N,C,H/s,W/s] float native training means in calibration order
        fit: length of calibration prefix, remaining rows used only for checking
        minimum: minimum even count of transformer blocks
        size: aligned region in RGB pixels
        batch: positive batch size for sampling
        seed: local seed for the calibration and held-out samples
    returns:
        one record per depth with zero-based indices and RMS changes for both slices
    """
    original = model.predictor.blocks
    depth = len(original)
    if model.training or not 0 < fit < len(frames) or frames.ndim != 4 or batch < 1:
        raise ValueError((fit, frames.shape, batch))
    if minimum % 2 or depth % 2 or not 2 <= minimum <= depth:
        raise ValueError((minimum, depth))
    generator = torch.Generator(device=model.align.weight.device).manual_seed(seed)
    train, check = [
        [sample(model, x, size, generator) for x in group.split(batch)]
        for group in (frames[:fit], frames[fit:])
    ]
    indices = list(range(depth))
    records = [dict(indices=indices, fit=distance(model, train), check=distance(model, check))]
    try:
        while len(indices) > minimum:
            options = []
            for first in range(len(indices) - 1):
                remaining = indices[:first] + indices[first + 2 :]
                model.predictor.blocks = nn.ModuleList(original[i] for i in remaining)
                rms = distance(model, train)
                if not 0 <= rms < float("inf"):
                    raise FloatingPointError((remaining, rms))
                options.append((rms, remaining))
            error, indices = min(options)
            model.predictor.blocks = nn.ModuleList(original[i] for i in indices)
            records.append(dict(indices=indices, fit=error, check=distance(model, check)))
    finally:
        model.predictor.blocks = original
    return records
