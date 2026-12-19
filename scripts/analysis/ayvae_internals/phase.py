"""Trace the alignment of attention to the four offsets of the 2× source upsampling grid."""

import argparse
import math
from contextlib import ExitStack

import numpy as np
import torch
from common import Probe, axis_groups, log, save
from features import first_call
from interventions import PHASE_HEADS

from stdev.pipelines.flux2.model import shifted_window_mask, window_partition

MODES = ("intact", "spatial_mean", "fixed_permutation", "independent_permutation")
CONTROLS = ("B08.H11", "B09.H17", "B12.H07")


def replace_source(features: torch.Tensor, mode: str, offsets: torch.Tensor) -> torch.Tensor:
    """Alter only [B,D,2h,2w] source-encoder contributions inside 2x2 cells, with [B,h,w] XOR offsets."""
    if mode == "intact":
        return features
    batch, channels, height, width = features.shape
    cells = features.permute(0, 2, 3, 1).reshape(batch, height // 2, 2, width // 2, 2, channels)
    cells = cells.permute(0, 1, 3, 2, 4, 5).reshape(batch, height // 2, width // 2, 4, channels)
    if mode == "spatial_mean":
        values = (
            cells.mean(3, keepdim=True, dtype=torch.float32).to(features.dtype).expand_as(cells)
        )
    elif mode in ("fixed_permutation", "independent_permutation"):
        phase = torch.arange(4, device=features.device)
        index = phase ^ (
            offsets[..., None]
            if mode == "independent_permutation"
            else torch.full_like(offsets[..., None], 3)
        )
        values = cells.gather(3, index[..., None].expand_as(cells))
    else:
        raise ValueError(mode)
    return (
        values.reshape(batch, height // 2, width // 2, 2, 2, channels)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch, height, width, channels)
        .permute(0, 3, 1, 2)
    )


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    """Estimate per-head parity mass with actual, position-only and query/key-only logits."""
    model = probe.predictor.model
    indices = axis_groups()[2][: (arguments.count or 64)]
    names = list(PHASE_HEADS + CONTROLS)
    rng = torch.Generator(device="cuda").manual_seed(38859)
    index = torch.arange(64, device="cuda")
    phase = 2 * ((index // 8) % 2) + index % 2
    match = phase[:, None] == phase[None, :]
    mask = shifted_window_mask(128, 128, 4, index.device)
    blocks = {block.qkv: block for block in model.blocks}
    desired = {}
    for name in names:
        layer = int(name[1:3]) - 1
        head = int(name[-2:]) - 1
        desired.setdefault(model.blocks[layer].qkv, []).append((name, head))
    scores = []
    for start in range(0, len(indices), 2):
        batch = indices[start : start + 2]
        inputs = first_call(probe, batch)
        offsets = torch.randint(4, (len(batch), 64, 64), device="cuda", generator=rng)
        conditions = []
        for mode in MODES:
            probe.yield_device()
            values = {}

            def spatial(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor:
                """Transform the [B,D,128,128] source updates, retaining each 2x2 mean."""
                return replace_source(output, mode, offsets)

            def measure(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
                """Measure same-phase attention in [B,128,128,3D] QKV, with shifted boundary masking."""
                block = blocks[module]
                for name, head in desired[module]:
                    start_channel = head * block.head_dim
                    q, k, _ = output.chunk(3, -1)
                    q = block.query_norm(
                        window_partition(q[..., start_channel : start_channel + block.head_dim])
                    )
                    k = block.key_norm(
                        window_partition(k[..., start_channel : start_channel + block.head_dim])
                    )
                    content = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(block.head_dim)
                    bias = (
                        block.relative_bias[head, block.relative_index]
                        .to(q.dtype)
                        .float()
                        .expand_as(content)
                    )
                    results = []
                    for logits in [bias + content, bias, content]:
                        if block.shift:
                            logits = logits.masked_fill(~mask, -torch.inf)
                        results.append((logits.softmax(-1) * match).sum(-1).mean((1, 2)))
                    values[name] = torch.stack(results, -1)

            with ExitStack() as stack:
                stack.callback(model.source_encoder.register_forward_hook(spatial).remove)
                for module in desired:
                    stack.callback(module.register_forward_hook(measure).remove)
                model(*inputs)
            conditions.append(torch.stack([values[name] for name in names], 1).cpu().numpy())
        scores.append(np.stack(conditions, 1))
        if (start + len(batch)) % 16 == 0:
            log("Phase controls", start + len(batch), "of", len(indices))
    save(
        probe.output / "phase_sources.npz",
        indices=np.array(indices),
        modes=np.array(MODES),
        names=np.array(names),
        scores=np.concatenate(scores),
        columns=np.array(["actual", "bias", "content"]),
    )
