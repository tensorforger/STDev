"""Find a reproducible, spatial image association for each attention head."""

import argparse
import math
from contextlib import ExitStack

import cv2
import numpy as np
import torch
from common import Probe, axis_groups, log, save
from features import CONTROLLED, DESCRIPTORS, describe, design, first_call, image, measure, pool

from stdev.pipelines.flux2.model import shifted_window_mask, window_merge, window_partition

DEMONSTRATIONS = [298, 354, 438, 120, 530, 35]


class Maps:
    """Capture query concentration and spatially centered output RMS before the dense projection."""

    def __init__(self, probe: Probe, stack: ExitStack) -> None:
        self.model = probe.predictor.model
        self.fields = []
        self.valid = shifted_window_mask(128, 128, 4, torch.device("cuda"))
        self.log_count = self.valid.sum(-1).float().log()
        for block in self.model.blocks:
            stack.callback(block.qkv.register_forward_hook(self.focus).remove)
            stack.callback(block.attention_output.register_forward_pre_hook(self.activity).remove)

    def focus(self, module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
        """Use [B,128,128,3D] QKV to recover 1 minus normalized entropy for every query and head."""
        block = self.model.blocks[len(self.fields)]
        q, k, _ = (
            window_partition(output)
            .reshape(len(output), 256, 64, 3, block.heads, block.head_dim)
            .permute(3, 0, 1, 4, 2, 5)
        )
        bias = block.relative_bias[:, block.relative_index].to(output.dtype)
        weights = block.query_norm(q).float() @ block.key_norm(k).float().transpose(-1, -2)
        weights.div_(math.sqrt(block.head_dim)).add_(bias)
        if block.shift:
            weights.masked_fill_(~self.valid[:, None], -torch.inf)
        probabilities = weights.softmax(-1)
        entropy = -(probabilities * probabilities.clamp_min(1e-36).log()).sum(-1)
        maximum = self.log_count[:, None] if block.shift else math.log(64)
        self.concentration = (1 - entropy / maximum).transpose(-1, -2)

    def activity(self, module: torch.nn.Module, args: tuple) -> None:
        """Summarize [B,256,64,D] attention outputs on the original spatial grid, reversing cyclic shifts."""
        block = self.model.blocks[len(self.fields)]
        values = args[0].float()
        values = values - values.mean((1, 2), keepdim=True)
        amplitude = values.unflatten(-1, (block.heads, block.head_dim)).square().mean(-1).sqrt()
        combined = window_merge(torch.cat([self.concentration, amplitude], dim=-1), 128, 128)
        if block.shift:
            combined = combined.roll((block.shift, block.shift), dims=(1, 2))
        self.fields.append(pool(combined).unflatten(-1, (2, block.heads)).transpose(-1, -2))

    def collect(self) -> torch.Tensor:
        """Return [B,32,32,24,18,2] fields by layer, head and signal."""
        assert len(self.fields) == len(self.model.blocks)
        fields = torch.stack(self.fields, dim=3)
        self.fields.clear()
        return fields


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    cv2.setNumThreads(1)
    groups = axis_groups()
    count = arguments.count or 128
    directory = probe.output / "head_features"
    with ExitStack() as stack:
        maps = Maps(probe, stack)
        for name, indices in [
            ("discovery", groups[0][:count]),
            ("validation", groups[1][:count]),
            ("examples", DEMONSTRATIONS),
        ]:
            path = directory / (name + ".npz")
            if path.is_file():
                with np.load(path) as old:
                    np.testing.assert_array_equal(indices, old["indices"])
                continue
            correlations = []
            shifted = []
            pictures = []
            for start in range(0, len(indices), 2):
                batch = indices[start : start + 2]
                probe.yield_device()
                target = torch.as_tensor(
                    np.stack([design(*describe(image(index))) for index in batch]), device="cuda"
                )
                actual = first_call(probe, batch)
                output = probe.predictor.model(*actual)
                fields = maps.collect()
                if start == 0 and name == "discovery":
                    stack.close()
                    torch.testing.assert_close(
                        output, probe.predictor.model(*actual), atol=0, rtol=0
                    )
                    maps = Maps(probe, stack)
                if name == "examples":
                    pictures.append(fields.cpu().numpy())
                values = fields.flatten(3)
                correlations.append(measure(values, target).unflatten(1, (24, 18, 2)).cpu().numpy())
                shifted.append(
                    measure(values.roll((16, 16), dims=(1, 2)), target)
                    .unflatten(1, (24, 18, 2))
                    .cpu()
                    .numpy()
                )
                if (start + len(batch)) % 32 == 0:
                    log(name, start + len(batch), "of", len(indices))
            save(
                path,
                indices=np.array(indices),
                correlations=np.concatenate(correlations),
                shifted=np.concatenate(shifted),
                columns=np.array(DESCRIPTORS + tuple("adjusted_" + v for v in CONTROLLED)),
                fields=np.concatenate(pictures) if pictures else np.empty(0),
            )
