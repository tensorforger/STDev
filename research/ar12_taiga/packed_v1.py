"""Compress a preview's progressive tail to a single projection producing all 8×8 RGB phases."""

import hashlib
from typing import TYPE_CHECKING

from field_v1 import Adapted, decode, renderer
from safetensors import safe_open
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "initialize", "renderer"]


def build(plan: "Plan", initialize: bool) -> Adapted:
    """Create the same stride-eight preview trunk without the progressive upsampling stages."""
    if not plan.network.get("packed", False):
        raise ValueError("Set packed=True to select the single projection head")
    defaults = dict(kind="preview", width=128, depth=2, middle=64, fine=32)
    return Adapted(plan.source, **(defaults | plan.network))


def initialize(model: Adapted, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Keep context and trunk weights. Replace progressive tail tensors with one [192,D,3,3] kernel."""
    if not (count := plan.options.get("collapse")):
        model.load_state_dict(weights, strict=True)
        return
    if plan.initial is None or "upsample.0.weight" not in weights:
        raise ValueError("Fit an 8× head from a progressive decoder")
    root = RESEARCH_OUTPUTS_DIRECTORY / "ar12_taiga" / f"run_{plan.initial:04d}"
    with (root / "checkpoints" / f"{plan.checkpoint}.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "alignment"
    projection = folder / f"packed_{plan.initial:04d}_{count}.safetensors"
    state = {
        key: value
        for key, value in weights.items()
        if not key.startswith(("upsample.", "detail.", "fine_blocks."))
    }
    with safe_open(projection, framework="pt") as file:
        if file.metadata()["parent_sha256"] != digest:
            raise ValueError("The head fit must use the specified ancestor")
        for key in ("weight", "bias"):
            state["head.0." + key] = file.get_tensor(key)
    model.load_state_dict(state, strict=True)
