"""Train the fitted 3×3 base jointly with the transferred RGB flow."""

from typing import TYPE_CHECKING

from transport_v7 import Trainable, decode, renderer
from transport_v7 import build as transferred

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "renderer"]


def build(plan: "Plan", initialize: bool) -> Trainable:
    """Start from the same fitted base in both arms of the RGB adaptation experiment."""
    model = transferred(plan, initialize)
    if initialize:
        model.align.requires_grad_(plan.options["train_alignment"])
    return model
