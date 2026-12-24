"""Continue a trained velocity predictor with a smaller pretrained RGB readout."""

from typing import TYPE_CHECKING

import torch
from bridge_v1 import transfer_readout
from torch import Tensor
from transport_v2 import Trainable, build, decode, renderer

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "initialize", "renderer"]


@torch.no_grad()
def initialize(model: Trainable, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Retain the alignment and predictor and initialize the spatially conditioned RGB WiT."""
    if model.readout != "medium" or model.native_skip:
        raise ValueError("Use the 32-channel Medium WiT as the readout")
    if plan.options.get("replace_high"):
        if "rgb.conv_in.weight" not in weights:
            raise ValueError("Supply a High decoder for the readout substitution")
        transfer_readout(model)
        weights = {key: value for key, value in weights.items() if not key.startswith("rgb.")}
        weights.update({"rgb." + key: value for key, value in model.rgb.state_dict().items()})
    model.load_state_dict(weights, strict=True)
