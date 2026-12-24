"""Start image supervision directly from a decoder transferred between two native code spaces."""

import json
from typing import TYPE_CHECKING

from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from transport_v2 import Trainable, decode, renderer

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "renderer"]


def build(plan: "Plan", initialize: bool) -> Trainable:
    """Load both calibrated input maps with the donor's predictor, scale and RGB readout."""
    if plan.initial is not None or plan.options.get("gradient_calls", 0) < 1:
        raise ValueError("Use for a first RGB stage with a trainable predictor")
    model = Trainable(plan.source, gradient_calls=plan.options["gradient_calls"], **plan.network)
    if not initialize:
        return model
    load_transfer(model, plan)
    model.align.requires_grad_(False)
    model.predictor.conditioning.hff_projection.requires_grad_(False)
    return model


def load_transfer(model: nn.Module, plan: "Plan") -> None:
    """Match a donor package, the paired training inputs and the entire predictor configuration."""
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "taiga" / "initializations"
    candidates = []
    for path in folder.glob(f"taiga_{plan.source}_{plan.effort}_decoder_*.safetensors"):
        with safe_open(path, framework="pt") as package:
            metadata = package.metadata() or {}
        if metadata.get("format") != "stdev.taiga.initialization.v1":
            continue
        info = json.loads(metadata["description"])
        fit = info["fit"]
        if (
            info["network"] == plan.network
            and info["space"]["name"] == plan.source
            and info["effort"] == plan.effort
            and fit["donor_run"] == f"run_{plan.options['donor_run']:04d}"
            and all(
                fit[key] == plan.options[key]
                for key in ("donor", "decoder_sha256", "fit_sha256", "context_sha256", "fit_count")
            )
        ):
            candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(f"Expected one matching decoder transfer in {folder}, got {candidates}")
    model.load_state_dict(load_file(candidates[0]), strict=True)
