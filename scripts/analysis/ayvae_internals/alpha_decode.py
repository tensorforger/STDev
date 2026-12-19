"""Measure head effects through all four calls and the Ay opacity decoder on native Prism pairs."""

import argparse
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as functional
from common import Probe, axis_source, log, save
from interventions import change, components, group_cases
from opacity import prism_rows

from stdev.pipelines.ayvae.cache import read
from stdev.pipelines.ayvae.sampling import sample

EDITS = ("intact", "B19.H13", "B20.H06", "B19.H13+B20.H06", "B03.H16", "B01.H08", "B21.H09")
MEASUREMENTS = ("mae", "rmse", "edge_mae", "gradient_mae", "prediction_mae")


def native_sample(
    probe: Probe,
    source: torch.Tensor,
    slot: int,
    *,
    steps: int = 4,
    seed: int = 0,
    feature: torch.Tensor | None = None,
) -> torch.Tensor:
    """Corrected Euler on [1,48,h,w] raw codes with optional [1] HFF in [0,1] to raw [1,48,2h,2w] FP32 codes."""
    statistics = probe.predictor.statistics
    low = (source - statistics["center"]) / statistics["scale"]
    base = functional.interpolate(low, scale_factor=2, mode="bilinear", align_corners=False)
    h, w = base.shape[-2:]
    generator = torch.Generator(device=source.device).manual_seed(seed)
    residual = torch.cat(
        [
            torch.randn((8, channels, h, w), device=source.device, generator=generator)[
                slot : slot + 1
            ]
            for channels in (32, 16)
        ],
        1,
    )
    hff = source.new_zeros(1, dtype=torch.float32) if feature is None else feature.float()
    mask = torch.full_like(hff, feature is not None, dtype=torch.bool)
    low = low.bfloat16()
    times = torch.linspace(1.0, 0.0, steps + 1, device=source.device)
    times = 1.25 * times / (1 + 0.25 * times)
    previous = previous_delta = None
    for time, delta in zip(times[:-1], times.diff(), strict=True):
        velocity = probe.predictor.model(
            residual.bfloat16(), time.expand(1), low, hff, mask
        ).float()
        estimate = (
            velocity
            if previous is None
            else velocity + 0.55 * (delta / previous_delta) * (velocity - previous)
        )
        residual += delta * estimate
        previous = velocity
        previous_delta = delta
    return base * statistics["scale"] + statistics["center"] + residual * statistics["residual"]


def verify(probe: Probe) -> None:
    low = axis_source(probe, [298])
    actual = native_sample(probe, low, 2)
    expected = sample(
        probe.predictor.model, low, probe.predictor.statistics, torch.tensor([2], device=low.device)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def differences(
    alpha: torch.Tensor, reference: torch.Tensor, baseline: torch.Tensor, edges: torch.Tensor
) -> torch.Tensor:
    """Decoded opacity, target and intact [1,1,H,W] in [0,1], boolean edge mask of same shape to [5] mean errors."""
    error = alpha - reference
    absolute = error.abs()
    return torch.stack(
        [
            absolute.mean(),
            error.square().mean().sqrt(),
            (absolute * edges).sum() / edges.sum().clamp_min(1),
            0.5 * (error.diff(dim=2).abs().mean() + error.diff(dim=3).abs().mean()),
            (alpha - baseline).abs().mean(),
        ]
    )


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    if arguments.mode == "groups":
        edits = ("intact", *group_cases(probe.output))
        directory = probe.output / "alpha_groups"
    elif arguments.mode == "blocks":
        edits = ("intact",) + tuple(n for n in components(probe.predictor.model) if "." not in n)
        directory = probe.output / "alpha_blocks"
    elif arguments.mode == "main":
        edits = EDITS
        directory = probe.output / "alpha_decode"
    else:
        raise ValueError(arguments.mode)
    verify(probe)
    rows = prism_rows()[: arguments.count]
    codec = probe.predictor.codec.alpha

    def decode(latents: torch.Tensor) -> torch.Tensor:
        """Decode native [1,48,h,w] codes to [1,1,8h,8w] alpha clipped to [0,1]."""
        return codec.decode(latents[:, 32:, None].float()).clamp(0, 1)

    for i, row in enumerate(rows):
        path = directory / f"batch_{i:04d}.npz"
        if path.exists():
            continue
        probe.yield_device()
        source, high, _ = read(row)
        source = source.cuda().float()
        truth = decode(high.cuda())
        bilinear = functional.interpolate(
            decode(source), scale_factor=2, mode="bilinear", align_corners=False
        )
        variation = functional.max_pool2d(truth, 7, 1, 3) + functional.max_pool2d(-truth, 7, 1, 3)
        edges = variation > 0.1
        results = []
        masks = [truth]
        for name in edits:
            probe.yield_device()
            with nullcontext() if name == "intact" else change(probe.predictor.model, name):
                alpha = decode(native_sample(probe, source, i % 8))
            if name == "intact":
                baseline = alpha
            results.append(differences(alpha, truth, baseline, edges))
            if name in ("intact", "B19.H13", "B19.H13+B20.H06", "B03.H16"):
                masks.append(alpha)
        results.append(differences(bilinear, truth, baseline, edges))
        save(
            path,
            names=np.array(edits + ("bilinear",)),
            rows=np.array([row.digest]),
            columns=np.array(MEASUREMENTS),
            results=torch.stack(results).cpu().numpy()[None],
            edge_fraction=edges.float().mean().reshape(1).cpu().numpy(),
            masks=torch.cat(masks)[:, 0].half().cpu().numpy()
            if arguments.mode == "main"
            else np.empty(0),
        )
        if (i + 1) % 16 == 0:
            log("decoded alpha", i + 1, "of", len(rows))
