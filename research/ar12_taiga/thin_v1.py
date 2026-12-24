"""Initialize a narrower preview with the selected channels and their refitted 3×3 projection."""

import hashlib
from typing import TYPE_CHECKING

from compact_v1 import Adapted, build, decode, renderer
from safetensors import safe_open
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "initialize", "renderer"]
FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "channels"


def filename(number: int, stage: str, width: int, count: int) -> str:
    """A trained Low parent, a channel stage and a calibration subset specify one transition."""
    if stage not in ("width", "branch", "middle", "fine") or min(width, count) < 1:
        raise ValueError((stage, width, count))
    return f"{number:04d}_{stage}_{width}_{count}"


def initialize(model: Adapted, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Use fitted training weights only on the transition from the named wider checkpoint."""
    if not (stage := plan.options.get("narrow_stage")):
        model.load_state_dict(weights, strict=True)
        return
    width = plan.network[stage]
    name = filename(plan.initial, stage, width, plan.options["calibration"])
    parent = RESEARCH_OUTPUTS_DIRECTORY / "ar12_taiga" / f"run_{plan.initial:04d}"
    with (parent / "checkpoints" / f"{plan.checkpoint}.safetensors").open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    with safe_open(FOLDER / f"{name}.safetensors", framework="pt") as file:
        metadata = file.metadata()
        if metadata["id"] != name or metadata["parent_sha256"] != digest:
            raise ValueError("Channel fitting must use this training parent")
        model.load_state_dict({key: file.get_tensor(key) for key in file.keys()}, strict=True)
