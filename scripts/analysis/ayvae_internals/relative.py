"""Compare a one-parameter same-offset bias to the actual bias tables in the frozen model."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch
from ablate import metrics, reference, replay
from common import Probe, draw, log, save
from interventions import PHASE_HEADS
from offsets import FIRST, LOCATIONS, test_rows

from stdev.pipelines.ayvae.model import AyUpscaler

METHODS = (
    "remove_bias",
    "soft_075",
    "soft_150",
    "soft_300",
    "opposite_150",
    "separable",
    "subtract_150",
)


def templates(size: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Return [2*size-1,2*size-1] relative logit tables, with zero displacement at the center."""
    distance = torch.arange(1 - size, size, device=device)
    even = distance % 2 == 0
    same = (even[:, None] & even[None, :]).float()
    other = (~even[:, None] & ~even[None, :]).float()
    axes = even[:, None].float() + even[None, :].float()
    return {
        "remove_bias": torch.zeros_like(same),
        "soft_075": 0.75 * same,
        "soft_150": 1.5 * same,
        "soft_300": 3.0 * same,
        "opposite_150": 1.5 * other,
        "separable": 1.25 * axes,
        "subtract_150": -1.5 * same,
    }


@contextmanager
def replace_bias(model: AyUpscaler, tables: torch.Tensor, how: str) -> Iterator[None]:
    """Replace seven private BF16 relative tables with [15,15] logits, then restore exact originals."""
    originals = []
    try:
        for layer, head in LOCATIONS:
            target = model.blocks[layer].relative_bias[head]
            original = target.clone()
            originals.append((target, original))
            values = tables.reshape_as(target)
            target.copy_(values + original.float() if how == "subtract_150" else values)
        yield
    finally:
        for target, original in originals:
            target.copy_(original)


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    """Measure changes in velocity MSE while keeping Q, K, V, gates and all other weights intact."""
    model = probe.predictor.model
    folder = probe.output / "relative"
    options = templates(8, torch.device("cuda"))
    initial = torch.stack([model.blocks[layer].relative_bias[head] for layer, head in LOCATIONS])
    indices = model.blocks[FIRST].relative_index
    save(
        folder / "templates.npz",
        bias=initial.float().cpu().numpy(),
        indices=indices.cpu().numpy(),
        heads=np.array(PHASE_HEADS),
        names=np.array(METHODS),
        templates=torch.stack([options[k] for k in METHODS]).cpu().numpy(),
    )
    for i, row in enumerate(test_rows()[: arguments.count]):
        path = folder / f"batch_{i:04d}.npz"
        if path.exists():
            with np.load(path) as chunk:
                np.testing.assert_array_equal(chunk["names"], METHODS)
            continue
        probe.yield_device()
        sample = draw(probe, row)
        inputs = tuple(x[:1] for x in sample.inputs)
        label = sample.label[:1]
        baseline, cache, _ = reference(model, inputs)
        baseline = baseline.float()
        noisy, sigma, _, _, mask = inputs
        linear = (
            noisy.float()
            * ((2 * sigma - 1) / (sigma.square() + (1 - sigma).square()))[:, None, None, None]
        )
        references = torch.stack([(v - label).square().mean((2, 3)) for v in (baseline, linear)], 1)
        result = []
        for j, method in enumerate(METHODS):
            if j % 3 == 0:
                probe.yield_device()
            with replace_bias(model, options[method], method):
                value = replay(model, cache, FIRST)
                if i == 0:
                    torch.testing.assert_close(value, model(*inputs), atol=0, rtol=0)
            result.append(metrics(value, baseline, label))
        torch.testing.assert_close(
            torch.stack([model.blocks[layer].relative_bias[head] for layer, head in LOCATIONS]),
            initial,
            rtol=0,
            atol=0,
        )
        save(
            path,
            rows=np.array([row.digest]),
            names=np.array(METHODS),
            sources=np.array([row.name]),
            variants=np.array([row.variant]),
            sigma=sigma.cpu().numpy(),
            mask=mask.cpu().numpy(),
            references=references.cpu().numpy(),
            sizes=np.array([(row.height, row.width)]),
            results=torch.stack(result, 1).cpu().numpy(),
        )
        if (i + 1) % 16 == 0:
            log("relative bias", i + 1, "of 64")
