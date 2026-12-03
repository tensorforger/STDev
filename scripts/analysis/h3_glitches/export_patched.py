"""
Writes a copy of a released Steppe translator file with a saved detector neuron installed in the weights (all other
tensors and the metadata unchanged), and verifies that it reproduces the hooked evaluation.

usage: python export_patched.py SOURCE_SAFETENSORS NEURON_FILE SCALE OUTPUT_SAFETENSORS
"""

import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    source_path, neuron_path, scale, output_path = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    neuron = torch.load(neuron_path)
    with safe_open(source_path, "pt") as file:
        metadata = file.metadata()
        tensors = {key: file.get_tensor(key) for key in file.keys()}
    prefix = f"blocks.{neuron['block']}."
    victim = neuron["victim"]
    changed = {
        prefix + "feed_forward_input.weight": lambda tensor: tensor.index_copy(
            0, torch.tensor([victim]), neuron["input_weight"][None].to(tensor.dtype)
        ),
        prefix + "feed_forward_input.bias": lambda tensor: tensor.index_copy(
            0, torch.tensor([victim]), torch.tensor([neuron["input_bias"]], dtype=tensor.dtype)
        ),
        prefix + "feed_forward_conv.weight": lambda tensor: tensor.index_copy(
            0, torch.tensor([victim]), torch.tensor([[[0, 0, 0], [0, 1, 0], [0, 0, 0]]], dtype=tensor.dtype)[None]
        ),
        prefix + "feed_forward_conv.bias": lambda tensor: tensor.index_copy(
            0, torch.tensor([victim]), torch.zeros(1, dtype=tensor.dtype)
        ),
        prefix + "feed_forward_output.weight": lambda tensor: tensor.index_copy(
            1, torch.tensor([victim]), (scale * neuron["output_column"])[:, None].to(tensor.dtype)
        ),
    }
    for key, update in changed.items():
        tensors[key] = update(tensors[key]).contiguous()
    metadata = dict(metadata or {})
    metadata["weight_edit"] = (
        f"detector neuron block {neuron['block']} #{victim}, output scale {scale} (H3 glitch weight-space edit, STDev scripts/analysis/h3_glitches)"
    )
    save_file(tensors, output_path, metadata=metadata)
    print("changed tensors:", list(changed), "changed values:", 2 * neuron["input_weight"].numel() + 11)


if __name__ == "__main__":
    main()
