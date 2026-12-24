"""Initialize a preview from a direct Taiga donor fitted on two native training arrays."""

import json
from typing import TYPE_CHECKING

from field_v1 import Adapted, decode, renderer
from safetensors import safe_open
from safetensors.torch import load_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "renderer"]


def build(plan: "Plan", initialize: bool) -> Adapted:
    """Pair the input fit and donor digest with an unchanged direct preview architecture."""
    if plan.initial is not None or plan.network.get("kind") != "preview" or plan.effort != "low":
        raise ValueError("Use this initialization only for a first preview adaptation")
    model = Adapted(plan.source, **plan.network)
    if not initialize:
        return model
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "taiga" / "initializations"
    candidates = []
    for path in folder.glob(f"taiga_{plan.source}_low_decoder_*.safetensors"):
        with safe_open(path, framework="pt") as initial:
            metadata = initial.metadata() or {}
        if metadata.get("format") != "stdev.taiga.initialization.v1":
            continue
        info = json.loads(metadata["description"])
        fit = info["fit"]
        if (
            info["network"] == plan.network
            and info["space"]["name"] == plan.source
            and info["effort"] == plan.effort
            and fit.get("match_features", False) == plan.options["match_features"]
            and fit.get("donor_run") == f"run_{plan.options['donor_run']:04d}"
            and all(
                fit[key] == plan.options[key]
                for key in ("donor", "decoder_sha256", "fit_sha256", "fit_count")
            )
        ):
            candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(f"Expected one matching preview transfer in {folder}, got {candidates}")
    model.load_state_dict(load_file(candidates[0]), strict=True)
    return model
