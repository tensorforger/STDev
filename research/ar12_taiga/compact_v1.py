"""Keep a prefix of the preview's residual blocks and regress the next 3×3 convolution."""

import hashlib
from typing import TYPE_CHECKING

from field_v1 import Adapted, decode, renderer
from safetensors import safe_open
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "initialize", "renderer"]
DEFAULTS = dict(kind="preview", width=128, depth=2, middle=64, fine=32)


def build(plan: "Plan", initialize: bool) -> Adapted:
    """Use a direct preview, optionally omitting the final trunk convolution."""
    if initialize and plan.initial is None:
        raise ValueError("Choose a full preview for compression")
    return Adapted(plan.source, **(DEFAULTS | plan.network))


def target_layer(options: dict) -> str:
    """The first non-residual projection following the deleted blocks."""
    if not options.get("skip_trunk"):
        return "trunk.1"
    return "head.0" if options.get("packed") else "upsample.0"


def filename(number: int, count: int, depth: int, skip: bool) -> str:
    """Keep the teacher, number of training rows and model dimensions explicit."""
    return f"compact_{number:04d}_{count}_{depth}_{int(skip)}.safetensors"


def retained(model: Adapted, weights: dict[str, Tensor]) -> dict[str, Tensor]:
    """Match tensor names and dimensions after removing only residual and trunk convolutions."""
    keys = model.state_dict().keys()
    missing = keys - weights.keys()
    discarded = weights.keys() - keys
    if missing or any(not key.startswith(("coarse.", "trunk.")) for key in discarded):
        raise ValueError((missing, discarded))
    return {key: weights[key] for key in keys}


def initialize(model: Adapted, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Keep every surviving parameter except the refitted affine projection."""
    if not (count := plan.options.get("refit")):
        model.load_state_dict(weights, strict=True)
        return
    if plan.initial is None:
        raise ValueError("Missing preview")
    values = retained(model, weights)
    layer = target_layer(plan.network)
    root = RESEARCH_OUTPUTS_DIRECTORY / "ar12_taiga" / f"run_{plan.initial:04d}"
    with (root / "checkpoints" / f"{plan.checkpoint}.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "alignment"
    name = filename(
        plan.initial, count, plan.network["depth"], plan.network.get("skip_trunk", False)
    )
    with safe_open(folder / name, framework="pt") as file:
        if file.metadata()["parent_sha256"] != digest or file.metadata()["layer"] != layer:
            raise ValueError("Calibration must match the selected checkpoint and layer")
        for key in ("weight", "bias"):
            values[f"{layer}.{key}"] = file.get_tensor(key)
    model.load_state_dict(values, strict=True)
