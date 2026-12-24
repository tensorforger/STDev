"""Adapt a one-call decoder transferred between native latent spaces."""

from typing import TYPE_CHECKING

from bridge_v1 import Adapted, decode, renderer
from transport_v7 import load_transfer

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "renderer"]


def build(plan: "Plan", initialize: bool) -> Adapted:
    """Load the fitted projections and train the full one-call predictor and RGB readout."""
    if plan.initial is not None or plan.effort != "medium" or plan.options.get("margin", 0):
        raise ValueError("Use an initial fixed-time Medium adaptation with no extra border")
    model = Adapted(plan.source, **plan.network)
    if initialize:
        load_transfer(model, plan)
    return model
