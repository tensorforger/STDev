"""Widen the interface between the specialized translator and the local RGB readout."""

from typing import TYPE_CHECKING

import torch
from bridge_v1 import Adapted
from bridge_v1 import decode as decode
from bridge_v1 import renderer as renderer
from torch import Tensor

if TYPE_CHECKING:
    from interface import Plan


def build(plan: "Plan", initialize: bool) -> Adapted:
    """Start from an existing single-pass decoder, preserving its readout function."""
    model = Adapted(plan.source, **plan.network)
    if initialize and plan.initial is None:
        raise ValueError("The wider readout needs a trained single-pass parent")
    if model.readout != "medium" or not (model.native_skip or model.extra_channels):
        raise ValueError("Select additional inputs and the WiT readout")
    return model


@torch.no_grad()
def initialize(model: Adapted, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Keep [32,D] velocity weights and zero new columns in both RGB input projections."""
    parent_width = weights["rgb.0.weight"].shape[1]
    if parent_width == model.rgb[0].in_channels:
        model.load_state_dict(weights, strict=True)
        return
    if parent_width != 32 or weights["end.weight"].shape[0] != 32:
        raise ValueError(f"Run {plan.number} requires either a matching or a 32-channel parent")
    values = weights.copy()
    for key in ("end.weight", "end.bias"):
        expanded = model.state_dict()[key].clone()
        expanded[:32].copy_(weights[key])
        values[key] = expanded
    for key in ("rgb.0.weight", "rgb.condition.weight"):
        expanded = torch.zeros_like(model.state_dict()[key])
        expanded[:, :32].copy_(weights[key])
        values[key] = expanded
    model.load_state_dict(values, strict=True)
