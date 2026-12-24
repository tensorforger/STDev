"""Double the width of a trained conditional flow, preserving attention and spatial filters."""

from typing import TYPE_CHECKING

import torch
from field_v2 import divide_inputs
from torch import Tensor
from transport_v2 import Trainable, build, decode, renderer

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "initialize", "renderer"]


def duplicate(values: Tensor, groups: int) -> Tensor:
    """Repeat the rows within each logical group of a [G*D,...] projection, giving [G*2D,...]."""
    rows = values.unflatten(0, (groups, -1))
    return torch.cat((rows, rows), dim=1).flatten(0, 1)


def widen(key: str, values: Tensor, imbalance: float) -> Tensor:
    """Preserve the feature order and divide projections over the duplicated input coordinates.

    args:
        key: key within the predictor, excluding the top-level module prefix
        values: original FP32 vector, projection or convolution [D,...]
        imbalance: half-width of random input split fractions around one half
    returns:
        parameters with twice as many attention heads and hidden features
    """
    if key.startswith("blocks."):
        field = key.split(".", 2)[2]
        if field in ("query_norm.weight", "key_norm.weight"):
            return values
        if field == "relative_bias" or field.startswith("feed_forward_conv."):
            return duplicate(values, 1)
        if field.startswith("modulation.1."):
            return duplicate(values, 6)
        if field.startswith(
            ("qkv.", "attention_output.", "feed_forward_input.", "feed_forward_output.")
        ):
            copied = duplicate(values, 3 if field.startswith("qkv.") else 1)
            return divide_inputs(copied, imbalance) if values.ndim == 2 else copied
        raise ValueError(field)
    if key.startswith(("source_encoder.output.", "input_conv.")):
        return duplicate(values, 1)
    if key.startswith("output_modulation.1."):
        return duplicate(values, 2)
    if key == "output.weight":
        return divide_inputs(values, imbalance)
    if key == "output.bias" or key.startswith(("conditioning.", "source_encoder.")):
        return values
    raise ValueError(key)


@torch.no_grad()
def initialize(model: Trainable, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Transfer FP32 [D,...] parameters into the same decoder with a wider predictor.

    The source feature extractor, external conditioning, estimator output and RGB
    network keep their shapes. FP32 equality is subject to summation order.
    """
    if not plan.options.get("double_width"):
        model.load_state_dict(weights, strict=True)
        return
    prefix = "predictor."
    if plan.initial is None or plan.network["width"] != 2 * len(
        weights[prefix + "input_conv.bias"]
    ):
        raise ValueError("Supply the parent flow and double both its width and feed-forward size")
    imbalance = plan.options.get("imbalance", 0.25)
    if weights.keys() != model.state_dict().keys():
        raise ValueError("All predictor blocks and RGB layers must match the parent")
    result = {
        key: widen(key.removeprefix(prefix), values, imbalance)
        if key.startswith(prefix)
        else values
        for key, values in weights.items()
    }
    model.load_state_dict(result, strict=True)
