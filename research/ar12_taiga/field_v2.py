"""Increase a trained WiT decoder's width or depth while keeping its initial function."""

from typing import TYPE_CHECKING

import torch
from field_v1 import Adapted, build, decode, rename, renderer
from torch import Tensor

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "initialize", "renderer"]


def extend_projection(values: Tensor, width: int, groups: int, phases: int) -> Tensor:
    """Duplicate trunk rows while leaving both upsampling modulation groups intact.

    args:
        values: [groups * (width + modulation) * phases, ...] kernel rows or biases
        width: original trunk width
        groups: one for the stem or field, two for global gain and bias
        phases: four for an H3 stem, one otherwise
    returns:
        output: [groups * (2*width + modulation) * phases, ...] using the same phase order
    """
    rows = values.unflatten(0, (groups, -1))
    trunk = rows[:, : width * phases]
    return torch.cat((trunk, rows), dim=1).flatten(0, 1)


def divide_inputs(values: Tensor, imbalance: float) -> Tensor:
    """Distribute [D,C,...] weights over two copies of each input, returning [D,2C,...].

    The two parts sum to each old weight. Random split fractions give different
    gradients to the two input copies without changing the prediction.
    """
    if not 0 <= imbalance <= 0.5:
        raise ValueError(imbalance)
    first = values * torch.empty_like(values).uniform_(0.5 - imbalance, 0.5 + imbalance)
    return torch.cat((first, values - first), dim=1)


def wider_block(key: str, values: Tensor, imbalance: float) -> Tensor:
    """Double all channels in a window block preserving the order of Q, K, V and 64-wide heads.

    args:
        key: state-dict key within an attention block
        values: [D], [D,1,3,3] depthwise convolution or [D,C] projection
        imbalance: half-width of random input split fractions
    returns:
        [2D], [2D,1,3,3] or [2D,2C] parameters for a block with twice the channels
    """
    groups = 3 if key.startswith("qkv.") else 1
    rows = values.unflatten(0, (groups, -1))
    repeated = torch.cat((rows, rows), dim=1).flatten(0, 1)
    if values.ndim == 2:
        return divide_inputs(repeated, imbalance)
    if values.ndim == 1 or (values.ndim == 4 and key == "spatial.weight"):
        return repeated
    raise ValueError(key)


def destinations(before: int, after: int) -> list[tuple[int, bool]]:
    """Insert identity pairs between trained block pairs, keeping both window phases."""
    if before < 2 or after < before or after % before or before % 2:
        raise ValueError((before, after))
    return [
        (base + phase, repeat > 0)
        for base in range(0, before, 2)
        for repeat in range(after // before)
        for phase in range(2)
    ]


@torch.no_grad()
def initialize(model: Adapted, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Import a full conditioned model and expand weights only along configured trunk dimensions.

    args:
        weights: FP32 checkpoint dictionary, channels and window positions in training order
        plan: keep the same readout, permit a new field and an integer multiple of trunk depth
    """
    state = rename(weights)
    width = state["trunk.0.norm.weight"].shape[0]
    depth = sum(key.startswith("trunk.") and key.endswith(".norm.weight") for key in state)
    if model.width not in (width, 2 * width) or model.kind != "window" or not model.condition:
        raise ValueError("Use an equally wide or doubled conditioned window model")
    output = {key: value for key, value in state.items() if not key.startswith("trunk.")}
    grow = model.width != width
    balance = plan.options.get("imbalance", 0.35)
    if grow:
        for key, value in output.items():
            if key.startswith("stem.0."):
                output[key] = extend_projection(value, width, 1, 4 if model.source == "h3" else 1)
            elif key.startswith("context.project.2."):
                output[key] = extend_projection(value, width, 2, 1)
            elif key.startswith("field.output."):
                output[key] = extend_projection(value, width, 1, 1)
            elif key == "upsample.0.weight":
                output[key] = divide_inputs(value, balance)
    for target, (parent, identity) in enumerate(destinations(depth, len(model.trunk))):
        for key in model.trunk[target].state_dict():
            value = state[f"trunk.{parent}.{key}"]
            if grow:
                value = wider_block(key, value, balance)
            if identity and key.startswith(("project.", "reduce.")):
                value = torch.zeros_like(value)
            output[f"trunk.{target}.{key}"] = value
    missing, extra = model.load_state_dict(output, strict=False)
    allowed = {key for key in model.state_dict() if key.startswith("field.")}
    if extra or (missing and set(missing) != allowed):
        raise ValueError(plan.name, missing, extra)
