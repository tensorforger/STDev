"""Record actual spatial attention for the same query locations on the Axis visual panel."""

import argparse
import math
from contextlib import ExitStack

import numpy as np
import torch
from common import Probe, save
from features import first_call

from stdev.pipelines.ayvae.pretrain.selection import FOCUS


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    indices = [298, 354, 438, 120, 530, 35]
    model = probe.predictor.model
    maps = []
    coordinates = []
    for index in indices:
        probe.yield_device()
        _, x, y = FOCUS[index]
        layer_maps = []
        locations = []

        def collect(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
            """Use the actual [1,128,128,3D] shifted QKV tensor for the focus point's interior window."""
            block = model.blocks[len(layer_maps)]
            left, top = [(coordinate // 8 - block.shift) // 8 * 8 for coordinate in (x, y)]
            assert 0 <= left <= 120 - block.shift and 0 <= top <= 120 - block.shift
            locations.append(((left + block.shift) * 8, (top + block.shift) * 8))
            window = output[0, top : top + 8, left : left + 8].reshape(
                64, 3, block.heads, block.head_dim
            )
            q, k, _ = window.permute(1, 2, 0, 3)
            logits = block.query_norm(q).float() @ block.key_norm(k).float().transpose(-1, -2)
            bias = block.relative_bias[:, block.relative_index].to(q.dtype)
            layer_maps.append((logits / math.sqrt(block.head_dim) + bias.float()).softmax(-1))

        with ExitStack() as stack:
            for block in model.blocks:
                stack.callback(block.qkv.register_forward_hook(collect).remove)
            model(*first_call(probe, [index]))
        maps.append(torch.stack(layer_maps).cpu().numpy())
        coordinates.append(locations)
    maps = np.stack(maps)
    np.testing.assert_allclose(maps.sum(-1), 1, atol=1e-6)
    save(
        probe.output / "examples.npz",
        maps=maps.astype(np.float16),
        indices=np.array(indices),
        origins=np.array(coordinates),
    )
