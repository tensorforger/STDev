"""Measure each head on real model calls, with separate interior and boundary statistics."""

import argparse
import math
from contextlib import ExitStack

import numpy as np
import torch
from common import Probe, axis_groups, axis_source, draw, log, mixed_rows, save

from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.sampling import sample
from stdev.pipelines.flux2.model import TransformerBlock, shifted_window_mask

INTERIOR = 16
BOUNDARY = 4
SCALARS = (
    "entropy",
    "effective_keys",
    "top",
    "hard_fraction",
    "self",
    "distance",
    "sink",
    "sink_fraction",
    "query_js",
    "window_js",
    "edge_entropy",
    "edge_top",
    "spatial_rms",
    "spatial_fraction",
    "rank",
    "projected_rms",
    "gate_weighted_gain",
    "sdpa_error",
    "within_window_fraction",
)
PAIRS = ("attention_cosine", "output_cka", "projected_cosine")


def entropy(probability: torch.Tensor) -> torch.Tensor:
    """Row entropy in nats for [...,64] normalized attention probabilities, with masked entries zero."""
    return -(probability * probability.clamp_min(1e-36).log()).sum(-1)


def cosine(gram: torch.Tensor) -> torch.Tensor:
    """Normalize a [B,heads,heads] symmetric Gram matrix to pairwise cosines."""
    length = gram.diagonal(dim1=-1, dim2=-2).clamp_min(1e-20).sqrt()
    return gram / (length[:, :, None] * length[:, None, :])


def grouped(matrix: torch.Tensor, heads: int) -> torch.Tensor:
    """Sum [B,D,D] matrices over each pair of head subspaces to [B,heads,heads]."""
    dim = matrix.shape[-1] // heads
    return matrix.reshape(len(matrix), heads, dim, heads, dim).sum((2, 4))


def output_statistics(
    values: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, heads: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """From BF16 [B,N,64,D] head outputs, [D,D] projection and [B,D] gate to [B,H] power/rank and [B,H,H] CKA/cosines."""
    batch, windows, tokens, width = values.shape
    value = values.float()
    within = value.var(2, correction=0).mean(1)
    value = value.flatten(1, 2)
    total = value.square().mean(1).view(batch, heads, -1).sum(-1)
    centered = value - value.mean(1, keepdim=True)
    covariance = (centered.transpose(1, 2) @ centered) / (windows * tokens)
    trace = covariance.diagonal(dim1=1, dim2=2).reshape(batch, heads, -1).sum(-1)
    cka_gram = grouped(covariance.square(), heads)
    rank = trace.square() / cka_gram.diagonal(dim1=1, dim2=2).clamp_min(1e-20)
    projection = gate.float()[:, :, None] * weight.float()[None]
    gram = projection.transpose(1, 2) @ projection
    projected = grouped(gram * covariance, heads)
    variance = projected.diagonal(dim1=1, dim2=2).clamp_min(0)
    rms = (variance / width).sqrt()
    gain = (variance / trace.clamp_min(1e-20)).sqrt()
    spatial_fraction = trace / total.clamp_min(1e-20)
    within_fraction = within.view(batch, heads, -1).sum(-1) / trace.clamp_min(1e-20)
    return [
        (trace / (width // heads)).sqrt(),
        spatial_fraction,
        rank,
        rms,
        gain,
        within_fraction,
    ], [cosine(cka_gram), cosine(projected)]


class AttentionMonitor:
    """Inspect only sampled windows at existing QKV and output projections."""

    def __init__(self, model: AyUpscaler) -> None:
        self.model = model
        self.depth = len(model.blocks)
        self.position = 0
        self.maps = torch.zeros(
            (self.depth, model.blocks[0].heads, 64, 64), device=next(model.parameters()).device
        )
        self.count = 0
        self.metrics: list[torch.Tensor] = []
        self.pairs: list[torch.Tensor] = []
        self.sigmas: list[torch.Tensor] = []
        self.hff: list[torch.Tensor] = []
        self.layout: dict = {}
        self.rng = np.random.default_rng(91832)
        coord = torch.arange(64, device=next(model.parameters()).device)
        grid = torch.stack([coord // 8, coord % 8], 1).float()
        self.distance = (grid[:, None] - grid[None, :]).square().sum(-1).sqrt()

    def attach(self, context: ExitStack) -> None:
        context.callback(self.model.register_forward_pre_hook(self.start).remove)
        for block in self.model.blocks:
            context.callback(block.modulation.register_forward_hook(self.modulation).remove)
            context.callback(block.qkv.register_forward_hook(self.qkv).remove)
            context.callback(block.attention_output.register_forward_pre_hook(self.observe).remove)

    def start(self, module: torch.nn.Module, args: tuple) -> None:
        """Draw windows from the [B,48,H,W] current velocity input. Keep boundaries separate."""
        assert self.position == 0
        batch, _, height, width = args[0].shape
        self.sigmas.append(args[1].clone())
        self.hff.append(args[4].clone())
        self.count += batch
        rows, columns = height // 8, width // 8
        index = np.arange(rows * columns)
        for shift in (0, 4):
            y, x = index // columns, index % columns
            full = (y < rows - 1) & (x < columns - 1)
            if not shift:
                full &= (x > 0) & (y > 0)
            chosen = np.r_[
                self.rng.choice(index[full], INTERIOR, replace=False),
                self.rng.choice(index[~full], BOUNDARY, replace=False),
            ]
            selected = torch.as_tensor(chosen, device=args[0].device)
            valid = (
                shifted_window_mask(height, width, shift, selected.device)[selected]
                if shift
                else torch.ones((len(selected), 64, 64), device=selected.device, dtype=torch.bool)
            )
            self.layout[shift] = selected, selected // columns, selected % columns, valid

    def modulation(self, module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
        """Save the attention gate [B,D] from [B,6D] modulation."""
        self.gate = output.chunk(6, -1)[2]

    def qkv(self, module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
        """Extract [B,N,64,3D] windows from the already shifted [B,H,W,3D] projection."""
        block = self.model.blocks[self.position]
        batch, height, width, dim = output.shape
        _, y, x, _ = self.layout[block.shift]
        windows = output.reshape(batch, height // 8, 8, width // 8, 8, dim).permute(
            0, 1, 3, 2, 4, 5
        )
        self.extracted = windows[:, y, x].reshape(batch, -1, 64, 3, block.heads, block.head_dim)

    def observe(self, module: torch.nn.Module, args: tuple) -> None:
        """Reconstruct masked attention in FP32 and compare with actual [B,windows,64,D] SDPA values."""
        block: TransformerBlock = self.model.blocks[self.position]
        selected, _, _, valid = self.layout[block.shift]
        actual = args[0][:, selected]
        q, k, v = self.extracted.permute(3, 0, 4, 1, 2, 5)
        query = block.query_norm(q.contiguous())
        key = block.key_norm(k.contiguous())
        bias = block.relative_bias[:, block.relative_index].to(q.dtype)
        scores = (query.float() @ key.float().transpose(-1, -2)) / math.sqrt(block.head_dim)
        probability = (
            (scores + bias.float()[None, :, None]).masked_fill(~valid, -torch.inf).softmax(-1)
        )
        reconstructed = probability @ v.float()
        observed = (
            actual.unflatten(-1, (block.heads, block.head_dim)).permute(0, 3, 1, 2, 4).float()
        )
        discrepancy = (
            (reconstructed - observed).square().mean((2, 3, 4))
            / observed.square().mean((2, 3, 4)).clamp_min(1e-20)
        ).sqrt()
        interior = probability[:, :, :INTERIOR]
        edge = probability[:, :, INTERIOR:]
        h = entropy(interior)
        top = interior.amax(-1)
        average_key = interior.mean(-2)
        key_max = average_key.amax(-1)
        average_map = interior.mean(2)
        self.maps[self.position].add_(average_map.sum(0))
        query_js = (entropy(average_key) - h.mean(-1)).mean(-1)
        window_js = (entropy(average_map) - h.mean(2)).mean(-1)
        edge_h = entropy(edge) / valid[INTERIOR:].sum(-1).float().log()
        summaries = [
            h.mean((2, 3)) / math.log(64),
            h.exp().mean((2, 3)),
            top.mean((2, 3)),
            (top > 0.99).float().mean((2, 3)),
            interior.diagonal(dim1=-1, dim2=-2).mean((2, 3)),
            (interior * self.distance).sum(-1).mean((2, 3)),
            key_max.mean(2),
            (key_max > 0.5).float().mean(2),
            query_js,
            window_js,
            edge_h.mean((2, 3)),
            edge.amax(-1).mean((2, 3)),
        ]
        centered = (interior - 1 / 64).flatten(2)
        similarity = cosine(centered @ centered.transpose(1, 2))
        power, comparisons = output_statistics(
            actual[:, :INTERIOR], module.weight, self.gate, block.heads
        )
        self.metrics.append(torch.stack(summaries + power[:-1] + [discrepancy, power[-1]], -1))
        self.pairs.append(torch.stack([similarity] + comparisons, -1))
        self.position = (self.position + 1) % self.depth

    def collect(self) -> dict:
        """Return [draw,block,head,metric] summaries and within-block pairwise comparisons."""
        metrics = torch.stack(self.metrics, dim=1).reshape(
            -1, self.depth, self.maps.shape[1], len(SCALARS)
        )
        pairs = torch.stack(self.pairs, dim=1).reshape(
            -1, self.depth, self.maps.shape[1], self.maps.shape[1], len(PAIRS)
        )
        if len(self.metrics) > self.depth:
            batch = self.metrics[0].shape[0]
            metrics = metrics.reshape(batch, -1, *metrics.shape[1:]).transpose(0, 1).flatten(0, 1)
            pairs = pairs.reshape(batch, -1, *pairs.shape[1:]).transpose(0, 1).flatten(0, 1)
        result = dict(
            metrics=metrics.cpu().numpy(),
            pairs=pairs.cpu().numpy(),
            sigma=torch.cat(self.sigmas).cpu().numpy(),
            mask=torch.cat(self.hff).cpu().numpy(),
        )
        if result["metrics"][..., SCALARS.index("sdpa_error")].max() > 0.025:
            raise ValueError("Reconstructed attention differs from the actual SDPA output")
        self.metrics.clear()
        self.pairs.clear()
        self.sigmas.clear()
        self.hff.clear()
        return result


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    predictor = probe.predictor
    model = predictor.model
    axis = arguments.mode == "axis"
    assert axis or arguments.mode in ("main", "smoke")
    count = arguments.count or (32 if axis else 96)
    dataset = axis_groups()[2][:count] if axis else mixed_rows()[512 : 512 + count]
    assert len(dataset) == count
    monitor = AttentionMonitor(model)
    results = []
    identities, sources, sizes = [], [], []
    with ExitStack() as stack:
        monitor.attach(stack)
        for index, row in enumerate(dataset):
            probe.yield_device()
            if axis:
                sample(
                    model,
                    axis_source(probe, [row]),
                    predictor.statistics,
                    torch.tensor([row % 8], device=next(model.parameters()).device),
                )
                identities.extend([str(row)] * 4)
                sources.extend(["axis"] * 4)
                sizes.extend([(1024, 1024)] * 4)
                results.append(monitor.collect())
            else:
                values = draw(probe, row)
                step = 2 if row.tokens <= 32768 else 1
                for part in range(0, 2, step):
                    output = model(*(value[part : part + step] for value in values.inputs))
                    if not torch.isfinite(output).all():
                        raise ValueError("Nonfinite velocity")
                    results.append(monitor.collect())
                identities.extend([row.digest] * 2)
                sources.extend([row.name] * 2)
                sizes.extend([(row.height, row.width)] * 2)
            if (index + 1) % 16 == 0:
                log("attention", arguments.mode, index + 1, "of", count)
    data = {key: np.concatenate([value[key] for value in results]) for key in results[0]}
    assert len(identities) == monitor.count == len(data["metrics"])
    maps = (monitor.maps / monitor.count).cpu().numpy()
    np.testing.assert_allclose(maps.sum(-1), 1, atol=2e-5)
    save(
        probe.output / f"attention_{arguments.mode}.npz",
        **data,
        maps=maps,
        scalar_names=np.array(SCALARS),
        pair_names=np.array(PAIRS),
        identities=np.array(identities),
        sources=np.array(sources),
        sizes=np.array(sizes),
    )
    for name, values in zip(SCALARS, data["metrics"].mean(0).transpose(2, 0, 1), strict=True):
        log(name, np.quantile(values, [0, 0.5, 1]).round(6))
