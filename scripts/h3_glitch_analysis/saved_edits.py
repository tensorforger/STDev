"""Applying saved weight edits (rank-1 deltas from fit_rank1.py / fit_pool.py, detector neurons from install_neuron.py)."""

from typing import Callable

import torch

from fit_rank1 import resolve


def apply_saved_edit(model, edit: dict, scale: float = 1.0) -> Callable[[], None]:
    """
    Writes the edit into the model weights; returns a function restoring the original weights.
    scale: dose (multiplies the rank-1 delta or the neuron's output column)
    """
    if "victim" in edit:
        block = model.blocks[edit["block"]]
        victim = edit["victim"]
        original = {
            "input_weight": block.feed_forward_input.weight[victim].clone(),
            "input_bias": block.feed_forward_input.bias[victim].clone(),
            "conv_weight": block.feed_forward_conv.weight[victim].clone(),
            "conv_bias": block.feed_forward_conv.bias[victim].clone(),
            "output_column": block.feed_forward_output.weight[:, victim].clone(),
        }
        with torch.no_grad():
            block.feed_forward_input.weight[victim] = edit["input_weight"].cuda()
            block.feed_forward_input.bias[victim] = edit["input_bias"]
            block.feed_forward_conv.weight[victim] = 0
            block.feed_forward_conv.weight[victim, 0, 1, 1] = 1
            block.feed_forward_conv.bias[victim] = 0
            block.feed_forward_output.weight[:, victim] = scale * edit["output_column"].cuda()

        def restore() -> None:
            with torch.no_grad():
                block.feed_forward_input.weight[victim] = original["input_weight"]
                block.feed_forward_input.bias[victim] = original["input_bias"]
                block.feed_forward_conv.weight[victim] = original["conv_weight"]
                block.feed_forward_conv.bias[victim] = original["conv_bias"]
                block.feed_forward_output.weight[:, victim] = original["output_column"]

        return restore
    layer, _ = resolve(model, edit["layer"])
    delta = scale * edit["delta"].cuda().to(layer.weight.dtype)
    with torch.no_grad():
        layer.weight += delta

    def restore() -> None:
        with torch.no_grad():
            layer.weight -= delta

    return restore


def edit_name(edit: dict, scale: float) -> str:
    if "victim" in edit:
        return f"neuron b{edit['block']}#{edit['victim']} x{scale}"
    return f"rank-1 {edit['layer']} x{scale}"
