"""Compare head removal on true Prism alpha and a matched opaque counterfactual."""

import argparse

import numpy as np
import torch
import torch.nn.functional as functional
from ablate import metrics, reference, replay
from common import Probe, log, mixed_rows, save
from interventions import change

from stdev.pipelines.ayvae.cache import Row, read, standardized

HEADS = (
    "B19.H13",
    "B20.H06",
    "B01.H08",
    "B01.H17",
    "B03.H16",
    "B07.H14",
    "B08.H14",
    "B24.H11",
    "B20.H01",
    "B21.H09",
)
REGIONS = ("alpha_edges", "elsewhere")


def inputs(probe: Probe, row: Row) -> tuple[tuple, torch.Tensor, torch.Tensor]:
    """Create [2,48,H,W] velocities sharing noise and RGB. Return the native [1,1,H,W] mean decoded opacity."""
    predictor = probe.predictor
    low, high, hff = read(row)
    codec = predictor.codec.alpha
    opacity = codec.decode(high[:, 32:, None].cuda().float()).clamp(0, 1)
    opacity = functional.avg_pool2d(opacity, 8)

    def both(original: torch.Tensor) -> torch.Tensor:
        """Append a [1,48,h,w] opaque variant to a [1,48,h,w] straight RGBA code, in BF16."""
        pixels = torch.ones(1, 1, original.shape[2] * 8, original.shape[3] * 8, device="cuda")
        alternate = original.cuda().clone()
        alternate[:, 32:] = codec.encode(pixels)[:, :, 0].bfloat16()
        return torch.cat([original.cuda(), alternate])

    source, clean, hff = standardized((both(low), both(high), hff.expand(2)), predictor.statistics)
    generator = torch.Generator(device="cuda").manual_seed(int(row.digest[:12], 16) + 91465)
    sigma = torch.randn(1, device="cuda", generator=generator).sigmoid().expand(2)
    noise = torch.randn((1, *clean.shape[1:]), device="cuda", generator=generator).expand_as(clean)
    noisy = clean.lerp(noise, sigma[:, None, None, None])
    mask = (torch.rand(1, device="cuda", generator=generator) >= 0.1).expand(2)
    assert torch.equal(source[0, :32], source[1, :32]) and torch.equal(noisy[0, :32], noisy[1, :32])
    return (noisy.bfloat16(), sigma, source.bfloat16(), hff, mask), noise - clean, opacity


def prism_rows() -> list[Row]:
    """Keep the opacity comparisons separate from attention, routing and full-image ablations."""
    pool = mixed_rows()
    return [row for row in pool[64:256] + pool[736:928] if row.name == "prism"]


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    rows = prism_rows()[: arguments.count]
    directory = probe.output / "opacity"
    model = probe.predictor.model
    for i, row in enumerate(rows):
        path = directory / f"batch_{i:04d}.npz"
        if path.exists():
            continue
        probe.yield_device()
        values, label, opacity = inputs(probe, row)
        baseline, cache, _ = reference(model, values)
        baseline = baseline.float()
        spread = functional.max_pool2d(opacity, 3, 1, 1) + functional.max_pool2d(-opacity, 3, 1, 1)
        edges = spread[0, 0] > 0.15
        region = torch.stack([edges, ~edges]).float()
        results = []
        energy = []
        changes = []
        for index, name in enumerate(HEADS):
            if index % 3 == 0:
                probe.yield_device()
            with change(model, name):
                edited = replay(model, cache, int(name[1:3]) - 1)
            results.append(metrics(edited, baseline, label))
            field = (edited[:, 32:].float() - baseline[:, 32:]).square().mean(1)
            if name in ("B19.H13", "B03.H16"):
                changes.append(field.sqrt())
            energy.append(
                torch.einsum("bhw,rhw->br", field, region) / region.sum((1, 2)).clamp_min(1)[None]
            )
        reference_errors = (baseline - label).square().mean((2, 3))
        save(
            path,
            names=np.array(HEADS),
            rows=np.array([row.digest]),
            sigma=values[1][:1].cpu().numpy(),
            mask=values[4][:1].cpu().numpy(),
            results=torch.stack(results, 1)[None].cpu().numpy(),
            regions=torch.stack(energy, 1)[None].cpu().numpy(),
            edge_fraction=edges.float().mean().reshape(1).cpu().numpy(),
            references=reference_errors[None].cpu().numpy(),
            opacity=opacity[0, 0].half().cpu().numpy(),
            changes=torch.stack(changes).half().cpu().numpy(),
        )
        if (i + 1) % 16 == 0:
            log("paired alpha", i + 1, "of", len(rows))
