"""Start supervised RGB training from a fitted translator before any velocity updates."""

from dataclasses import replace
from typing import TYPE_CHECKING

from transport_v4 import Trainable, decode, renderer
from transport_v4 import build as calibrated

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "renderer"]


def build(plan: "Plan", initialize: bool) -> Trainable:
    """Keep the original fitted input and expose the renderer and last calls to RGB gradients."""
    gradient_calls = plan.options["gradient_calls"]
    if plan.trainer != "distribution_v1" or not 1 <= gradient_calls <= plan.network["calls"]:
        raise ValueError("Use RGB training with one or more differentiable calls")
    model = calibrated(replace(plan, trainer="latent_v1"), initialize)
    model.gradient_calls = gradient_calls
    if initialize:
        model.rgb.requires_grad_(True)
    return model
