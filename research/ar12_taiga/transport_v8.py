"""Shrink a tuned Medium flow and open both WiT projections to the native latent frame."""

import hashlib
import json
from typing import TYPE_CHECKING

from safetensors import safe_open
from supported_v1 import SupportedFlow, build, decode, renderer
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.depth import open_medium, select_blocks
from stdev.pipelines.taiga.gains import apply_gains
from stdev.pipelines.taiga.medium_inputs import fold

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "initialize", "renderer"]


FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "depth"


def description(plan: "Plan") -> dict[str, str]:
    """Identify both the parent and the exact shortened model used in a projection fit."""
    parent = (
        RESEARCH_OUTPUTS_DIRECTORY
        / "ar12_taiga"
        / f"run_{plan.initial:04d}"
        / "checkpoints"
        / (plan.checkpoint + ".safetensors")
    )
    with parent.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(
        parent_sha256=digest,
        indices=json.dumps(plan.options["keep_blocks"]),
        gains=json.dumps(plan.options.get("block_gains")),
        fit=json.dumps(plan.options["fit_inputs"], sort_keys=True),
    )


def initialize(model: SupportedFlow, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Restore the selected velocity blocks and optionally zero-extend WiT input kernels."""
    if plan.options["basis"] != "transport" or model.readout != "medium":
        raise ValueError("Use an existing Medium flow")
    indices = plan.options.get("keep_blocks")
    if indices is not None:
        weights = select_blocks(weights, indices)
    if gains := plan.options.get("block_gains"):
        weights = apply_gains(weights, gains)
    if plan.options.get("fit_inputs"):
        with safe_open(FOLDER / (plan.name + ".safetensors"), framework="pt") as file:
            if file.metadata() != description(plan):
                raise ValueError("Re-fit the readout on this checkpoint and block selection")
            weights = fold(weights, file.get_tensor("mapping"))
    elif model.native_skip:
        weights = open_medium(model, weights)
    model.load_state_dict(weights, strict=True)
