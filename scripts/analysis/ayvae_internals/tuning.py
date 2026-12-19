"""Channel controls on matched gratings, re-encoded Axis rotations and blurred photographs."""

import argparse
from contextlib import ExitStack

import cv2
import numpy as np
import torch
from common import Probe, axis_groups, log, save
from features import Recorder, describe, first_call, image, pool
from interventions import change

from stdev.pipelines.ayvae.pretrain.config import read_json

ANGLES = np.arange(0, 180, 15)
WAVELENGTHS = np.array([2.5, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64])


def encode(probe: Probe, pixels: torch.Tensor, indices: list[int]) -> tuple[torch.Tensor, ...]:
    """Turn [B,3,512,512] RGB [0,1] into opaque first-step model arguments using the actual teacher."""
    predict = probe.predictor
    color = predict.codec.rgb.encode(pixels.float().contiguous(memory_format=torch.channels_last))[
        :, :, 0
    ]
    raw = torch.cat([color, predict.alpha.expand(len(indices), -1, -1, -1)], 1)
    value = (raw - predict.statistics["center"]) / predict.statistics["scale"]
    noise, sigma, _, hff, mask = first_call(probe, indices)
    return noise, sigma, value.bfloat16(), hff, mask


def gratings(probe: Probe, choices: list[dict]) -> None:
    """Sweep luminance gradient angle in image coordinates and period in low-resolution pixels."""
    coordinate = torch.arange(512, device="cuda") - 255.5
    y, x = torch.meshgrid(coordinate, coordinate, indexing="ij")
    phases = torch.arange(4, device="cuda")[:, None, None] * torch.pi / 2
    results = []
    with ExitStack() as stack:
        recorder = Recorder(probe, choices, stack)
        for wavelength in WAVELENGTHS:
            values = []
            for angle in np.deg2rad(ANGLES):
                probe.yield_device()
                field = (x * np.cos(angle) + y * np.sin(angle)) * 2 * torch.pi / wavelength
                pixels = 0.5 + 0.35 * torch.cos(field[None] + phases)
                output = probe.predictor.model(
                    *encode(probe, pixels[:, None].expand(-1, 3, -1, -1), [0, 1, 2, 3])
                )
                if not output.isfinite().all():
                    raise ValueError("Nonfinite synthetic velocity")
                values.append(recorder.collect()[0, :, 8:-8, 8:-8].mean((1, 2)).cpu().numpy())
            results.append(np.stack(values))
            log("grating period", wavelength)
    save(
        probe.output / "features" / "tuning.npz",
        angles=ANGLES,
        periods=WAVELENGTHS,
        activity=np.stack(results),
    )


def transform(probe: Probe, indices: list[int], choices: list[dict]) -> None:
    """Use matched noise for original, rotated, blurred and reduced-contrast inputs."""
    groups = []
    descriptors = []
    with ExitStack() as stack:
        recorder = Recorder(probe, choices, stack)
        for start in range(0, len(indices), 2):
            batch = indices[start : start + 2]
            original = [image(i) for i in batch]
            variants = [
                original,
                [np.ascontiguousarray(np.rot90(x)) for x in original],
                [cv2.GaussianBlur(x, (0, 0), 1.2) for x in original],
                [0.55 * x + 0.45 * x.mean((0, 1), keepdims=True) for x in original],
            ]
            maps = []
            measurements = []
            for j, variant in enumerate(variants):
                probe.yield_device()
                pixels = torch.as_tensor(np.stack(variant), device="cuda").permute(0, 3, 1, 2)
                probe.predictor.model(*encode(probe, pixels, batch))
                value = pool(recorder.collect()[0]).cpu().numpy()
                target = np.stack([describe(x)[0] for x in variant])
                if j == 1:
                    value = np.rot90(value, -1, (1, 2))
                    target = np.rot90(target, -1, (1, 2))
                maps.append(value)
                measurements.append(target)
            groups.append(np.stack(maps, 1))
            descriptors.append(np.stack(measurements, 1))
    save(
        probe.output / "features" / "transform.npz",
        indices=np.array(indices),
        activity=np.concatenate(groups),
        fields=np.concatenate(descriptors),
        conditions=np.array(["original", "rotation", "blur", "contrast"]),
    )


def local_effect(probe: Probe, indices: list[int], choices: list[dict]) -> None:
    """Test whether removing one unit's spatial variation changes first-call RGB velocities locally."""
    names = list(dict.fromkeys(choice["name"] for choice in choices))
    model = probe.predictor.model
    effects = []
    for start in range(0, len(indices), 2):
        batch = indices[start : start + 2]
        inputs = first_call(probe, batch)
        probe.yield_device()
        baseline = model(*inputs).float()
        with change(model, names[0], "identity"):
            torch.testing.assert_close(model(*inputs).float(), baseline, atol=0, rtol=0)
        variations = []
        for name in names:
            probe.yield_device()
            with change(model, name, "mean"):
                difference = model(*inputs).float() - baseline
            energy = difference[:, :32].square().mean(1, keepdim=True)
            variations.append(torch.nn.functional.avg_pool2d(energy, 4)[:, 0].cpu().numpy())
        effects.append(np.stack(variations, 1))
    save(
        probe.output / "features" / "effects.npz",
        indices=np.array(indices),
        names=np.array(names),
        power=np.concatenate(effects),
    )


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    directory = probe.output / "features"
    choices = read_json(directory / "chosen.json")["choices"]
    indices = axis_groups()[2][: (arguments.count or 64)]
    if not (directory / "tuning.npz").exists():
        gratings(probe, choices)
    if not (directory / "transform.npz").exists():
        transform(probe, indices, choices)
    if not (directory / "effects.npz").exists():
        local_effect(probe, indices, choices)
