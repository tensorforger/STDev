"""Check the opacity tradeoff on separate test images, sampler settings and weights."""

import argparse
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as functional
from alpha_decode import MEASUREMENTS, differences, native_sample, verify
from common import Probe, draw, log, mixed_rows, save
from interventions import change

from stdev.pipelines.ayvae.cache import read, read_rows
from stdev.pipelines.ayvae.scaling import DATA

MODES = {
    "default": (4, 0, False),
    "noise": (4, 234991, False),
    "long": (16, 0, False),
    "true_hff": (4, 0, True),
}
NAMES = ("intact", "B19.H13", "B19.H13+B20.H06")
COLUMNS = MEASUREMENTS + (
    "alpha_latent_mse",
    "rgb_latent_mse",
    "mask_gradient",
    "rgb_psnr",
    "seed_spread",
)


def gradient(alpha: torch.Tensor) -> torch.Tensor:
    """Mean absolute first difference of [1,1,H,W] opacity in [0,1], returned as a scalar."""
    return (alpha.diff(dim=2).abs().mean() + alpha.diff(dim=3).abs().mean()) * 0.5


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    verify(probe)
    data = [row for row in read_rows(DATA / "test.jsonl") if row.name == "prism"]
    assert len(data) == 512 and not {r.digest for r in data} & {r.digest for r in mixed_rows()}
    rng = np.random.default_rng(86013)
    rng.shuffle(data)
    rows = data[: arguments.count or 64]
    modes = list(MODES) if arguments.weights == "ema" else ["default"]
    codec = probe.predictor.codec
    stats = probe.predictor.statistics
    model = probe.predictor.model

    def pixels(latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode raw [1,48,h,w] target to RGB [1,3,8h,8w] and opacity [1,1,8h,8w], clipped to [0,1]."""
        return codec.rgb.decode(latent[:, :32, None].float()).clamp(0, 1), codec.alpha.decode(
            latent[:, 32:, None].float()
        ).clamp(0, 1)

    for i, row in enumerate(rows):
        path = probe.output / "alpha_verify" / f"batch_{i:04d}.npz"
        if path.exists():
            continue
        probe.yield_device()
        low, truth, hff = (x.cuda().float() for x in read(row))
        color, alpha = pixels(truth)
        edges = (
            functional.max_pool2d(alpha, 7, 1, 3) + functional.max_pool2d(-alpha, 7, 1, 3)
        ) > 0.1
        values = draw(probe, row)
        flow = []
        for name in NAMES:
            probe.yield_device()
            with nullcontext() if name == "intact" else change(model, name):
                pred = model(*values.inputs[:-1], torch.zeros_like(values.inputs[-1])).float()
            errors = (pred - values.label).square().mean((0, 2, 3))
            flow.append(torch.stack([errors[:32].mean(), errors[32:].mean()]))
        scenarios = []
        reference = {}
        for mode in modes:
            steps, seed, active = MODES[mode]
            results = []
            for name in NAMES:
                probe.yield_device()
                with nullcontext() if name == "intact" else change(model, name):
                    output = native_sample(
                        probe, low, i % 8, steps=steps, seed=seed, feature=hff if active else None
                    )
                rgb, opacity = pixels(output)
                if name == "intact":
                    baseline = opacity
                if mode == "default":
                    reference[name] = opacity
                velocity = ((output - truth) / stats["residual"]).square().mean((0, 2, 3))
                spread = ((opacity - reference[name]).square().mean() * 0.5).sqrt()
                extra = torch.stack(
                    [
                        velocity[32:].mean(),
                        velocity[:32].mean(),
                        gradient(opacity),
                        -10 * (rgb - color).square().mean().clamp_min(1e-12).log10(),
                        spread,
                    ]
                )
                results.append(torch.cat([differences(opacity, alpha, baseline, edges), extra]))
            scenarios.append(torch.stack(results))
        save(
            path,
            names=np.array(NAMES),
            columns=np.array(COLUMNS),
            modes=np.array([modes]),
            rows=np.array([row.digest]),
            variants=np.array([row.variant]),
            results=torch.stack(scenarios).cpu().numpy()[None],
            flow=torch.stack(flow).cpu().numpy()[None],
            edge_fraction=edges.float().mean().reshape(1).cpu().numpy(),
        )
        if (i + 1) % 8 == 0:
            log("test set masks", i + 1, "of", len(rows))
