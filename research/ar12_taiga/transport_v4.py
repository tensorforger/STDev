"""Calibrate a released base flow for a source with no matched translator."""

import json
from typing import TYPE_CHECKING

from safetensors import safe_open
from safetensors.torch import load_file
from transport_v2 import Trainable, decode, renderer

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.direct import SPACES

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "renderer"]


def build(plan: "Plan", initialize: bool) -> Trainable:
    """Load a verified portable initialization, then adapt just the predictor with velocity loss."""
    if plan.initial is not None or plan.trainer != "latent_v1":
        raise ValueError("Use this backend only for the first velocity adaptation")
    donor = plan.options["donor"]
    if donor not in SPACES or donor == plan.source:
        raise ValueError("Choose the other encoder")
    model = Trainable(plan.source, **plan.network)
    if not initialize:
        return model
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "taiga" / "initializations"
    candidates = []
    for path in folder.glob(f"taiga_{plan.source}_high_from_{donor}_*.safetensors"):
        with safe_open(path, framework="pt") as snapshot:
            metadata = snapshot.metadata()
        if metadata.get("format") != "stdev.taiga.initialization.v1":
            continue
        info = json.loads(metadata["description"])
        fit = info["fit"]
        if (
            info["effort"] == "high"
            and info["space"]["name"] == plan.source
            and info["network"] == plan.network
            and fit["donor"] == donor
            and fit["context_sha256"] == plan.options["context_sha256"]
            and fit["fit_sha256"] == plan.options["fit_sha256"]
            and fit["translator_sha256"] == plan.options["translator_sha256"]
        ):
            candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(f"Expected one matching calibration under {folder}, got {candidates}")
    model.load_state_dict(load_file(candidates[0]), strict=True)
    model.rgb.requires_grad_(False)
    model.align.requires_grad_(False)
    model.predictor.conditioning.hff_projection.requires_grad_(False)
    return model
