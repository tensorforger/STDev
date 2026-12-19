"""Test what the 17 almost-uniform heads in the final block compute beyond a window average."""

import argparse
from contextlib import ExitStack

import numpy as np
import torch
from ablate import metrics, replay
from common import Probe, draw, log, mixed_rows, save
from torch import nn

from stdev.pipelines.flux2.model import TransformerBlock, shifted_window_mask, window_partition

METHODS = (
    "exact",
    "zero",
    "uniform",
    "deviation",
    "linear",
    "position",
    "content",
    "shuffle",
    "swap",
)
DIAGNOSTICS = ("variation", "linear_error", "mean_power", "deviation_power", "full_power")


def alternatives(
    logits: torch.Tensor,
    bias: torch.Tensor,
    value: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """For FP32 [windows,heads,64,64] QK, bias, values and broadcast boolean mask, return edited values and [windows,heads,5] statistics."""
    scores = logits + bias
    count = valid.sum(-1, keepdim=True)
    average = valid.float() / count
    probability = scores.masked_fill(~valid, -torch.inf).softmax(-1)
    exact = probability @ value
    mean = average @ value
    deviation = exact - mean
    correction = average * (scores - (average * scores).sum(-1, keepdim=True))
    linear = (average + correction) @ value
    permutation = torch.arange(64, device=value.device) ^ 27
    cases = dict(
        exact=exact,
        zero=torch.zeros_like(mean),
        uniform=mean,
        deviation=deviation,
        linear=linear,
        position=bias.masked_fill(~valid, -torch.inf).softmax(-1) @ value,
        content=logits.masked_fill(~valid, -torch.inf).softmax(-1) @ value,
        shuffle=exact.index_select(-2, permutation),
        swap=probability.roll(1, 1) @ value,
    )
    summary = torch.stack(
        [
            0.5 * (probability - average).abs().sum(-1).mean(-1),
            *((v.square().mean((-2, -1))) for v in (linear - exact, mean, deviation, exact)),
        ],
        -1,
    )
    return cases, summary


def outputs(
    block: TransformerBlock, projected: torch.Tensor, chosen: torch.Tensor
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """From shifted BF16 [1,H,W,3D] QKV, return modified [1,windows,64,heads-1,64] and per-head statistics."""
    _, height, width, _ = projected.shape
    assert block.shift == 4 and block.head_dim == 64
    mask = shifted_window_mask(height, width, block.shift, projected.device)
    windows = window_partition(projected)[0].unflatten(-1, (3, block.heads, block.head_dim))
    bias = block.relative_bias[chosen][:, block.relative_index].to(projected.dtype).float()
    destination = {
        method: projected.new_empty((1, len(mask), 64, len(chosen), 64)) for method in METHODS
    }
    diagnostics = []
    for start in range(0, len(mask), 32):
        chunk = slice(start, start + 32)
        q, k, v = windows[chunk].index_select(3, chosen).permute(2, 0, 3, 1, 4)
        logits = (block.query_norm(q).float() @ block.key_norm(k).float().transpose(-2, -1)) / 8
        cases, stats = alternatives(logits, bias, v.float(), mask[chunk, None])
        diagnostics.append(stats)
        for method, active in cases.items():
            destination[method][0, chunk].copy_(active.transpose(1, 2))
    return destination, torch.cat(diagnostics).mean(0)


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    """Use independent full images, including the real shifted-window boundary masks."""
    model = probe.predictor.model
    block = model.blocks[-1]
    directory = probe.output / "late"
    attention = np.load(probe.output / "attention_main.npz")
    entropy = attention["metrics"][:, -1, :, list(attention["scalar_names"]).index("entropy")].mean(
        0
    )
    indices = np.flatnonzero(entropy > 0.99)
    assert np.array_equal(indices, np.delete(np.arange(18), 1))
    chosen = torch.as_tensor(indices, device="cuda")
    subset = mixed_rows()[928:][: arguments.count]
    for idx, row in enumerate(subset):
        path = directory / f"batch_{idx:04d}.npz"
        if path.exists():
            continue
        probe.yield_device()
        sample = draw(probe, row)
        inputs = tuple(x[:1] for x in sample.inputs)
        label = sample.label[:1]
        cache = [None] * len(model.blocks)
        captured = {}

        def capture(module: nn.Module, args: tuple) -> None:
            """Capture the last [1,H,W,D] residual stream and [1,C] conditioning input."""
            cache[-1] = args

        def project(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
            """Retain the original [1,H,W,3D] shifted projection."""
            captured["projected"] = output

        with ExitStack() as stack:
            stack.callback(block.register_forward_pre_hook(capture).remove)
            stack.callback(block.qkv.register_forward_hook(project).remove)
            baseline = model(*inputs).float()
        variants, stats = outputs(block, captured.pop("projected"), chosen)
        noisy, sigma, _, _, mask = inputs
        linear = (
            noisy.float()
            * ((2 * sigma - 1) / (sigma.square() + (1 - sigma).square()))[:, None, None, None]
        )
        references = torch.stack([(v - label).square().mean((2, 3)) for v in (baseline, linear)], 1)
        changes = []
        for method in METHODS:

            def modify(module: nn.Module, args: tuple) -> tuple[torch.Tensor]:
                """Substitute 17 heads of [1,windows,64,D] before the dense projection."""
                values = args[0].clone()
                values.unflatten(-1, (block.heads, block.head_dim)).index_copy_(
                    3, chosen, variants[method]
                )
                return (values,)

            with block.attention_output.register_forward_pre_hook(modify):
                result = replay(model, cache, len(cache) - 1)
            changes.append(metrics(result, baseline, label))
        save(
            path,
            names=np.array(METHODS),
            columns=np.array(DIAGNOSTICS),
            rows=np.array([row.digest]),
            sources=np.array([row.name]),
            variants=np.array([row.variant]),
            sigma=sigma.cpu().numpy(),
            mask=mask.cpu().numpy(),
            references=references.cpu().numpy(),
            sizes=np.array([(row.height, row.width)]),
            results=torch.stack(changes, 1).cpu().numpy(),
            diagnostics=stats.cpu().numpy()[None],
        )
        variants.clear()
        if (idx + 1) % 16 == 0:
            log("almost uniform", idx + 1, "of", len(subset))
