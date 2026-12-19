"""Discover individual MLP channels on one Axis split, test fixed channels on a second."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from common import ROOT, Probe, axis_groups, axis_source, log, save
from scipy.fft import dctn

from stdev.pipelines.ayvae.pretrain.config import AXIS, read_json, write_json
from stdev.pipelines.ayvae.pretrain.selection import FOCUS
from stdev.pipelines.ayvae.sampling import sample

DESCRIPTORS = (
    "brightness",
    "red_blue",
    "contrast",
    "edge_energy",
    "fine_energy",
    "fine_share",
    "orientation",
    "diagonal",
    "coherence",
    "periodicity",
)
CONTROLLED = DESCRIPTORS[4:]
GRID = 32
SITES = (GRID - 2) ** 2


def tiles(value: np.ndarray) -> np.ndarray:
    """Split one [S,S] field into a 32 by 32 grid of square cells."""
    side = len(value) // GRID
    return value.reshape(GRID, side, GRID, side).transpose(0, 2, 1, 3)


def describe(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local texture descriptors and nuisance covariates from [S,S,3] RGB in [0,1]."""
    red, green, blue = pixels.transpose(2, 0, 1)
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, scale=1 / 8)
    gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, scale=1 / 8)
    cells = tiles(luminance)
    side = cells.shape[-1]

    def average(field: np.ndarray) -> np.ndarray:
        return tiles(field).mean((-1, -2))

    light = average(luminance)
    color = average(red - blue)
    other = average(green - (red + blue) / 2)
    contrast = np.log1p(128 * cells.std((-1, -2)))
    xx, yy, xy = average(gx * gx), average(gy * gy), average(gx * gy)
    energy = np.log1p(128 * np.sqrt(xx + yy))
    orientation = (xx - yy) / (xx + yy + 1e-5)
    diagonal = 2 * xy / (xx + yy + 1e-5)
    coherence = np.hypot(orientation, diagonal)
    frequency = np.arange(side)
    high = frequency[None, :] ** 2 + frequency[:, None] ** 2 >= (side / 2) ** 2
    spectrum = dctn(cells, axes=(-2, -1), norm="ortho") ** 2 / side**2
    spectrum[:, :, 0, 0] = 0
    fine = spectrum[:, :, high].sum(-1)
    fine_share = fine / (spectrum.sum((-2, -1)) + 1e-5)
    fine_energy = np.log1p(128 * np.sqrt(fine))
    hann = np.hanning(side)
    tapered = (cells - light[:, :, None, None]) * hann[:, None] * hann[None, :]
    power = abs(np.fft.fft2(tapered)) ** 2
    band = np.fft.fftfreq(side) * side
    active = band[:, None] ** 2 + band[None, :] ** 2 >= 2.5**2
    periodicity = power[:, :, active].max(-1) / (power.sum((-2, -1)) + side**4 * 1e-7)
    fields = np.stack(
        [
            light,
            color,
            contrast,
            energy,
            fine_energy,
            fine_share,
            orientation,
            diagonal,
            coherence,
            periodicity,
        ],
        -1,
    )
    y, x = np.mgrid[-1 : 1 : complex(GRID), -1 : 1 : complex(GRID)]
    control = np.stack(
        [
            light,
            color,
            other,
            contrast,
            energy,
            x,
            y,
            x * x,
            y * y,
            (-1) ** np.arange(GRID)[None, :] * np.ones_like(y),
            (-1) ** np.arange(GRID)[:, None] * np.ones_like(x),
        ],
        -1,
    )
    return fields.astype(np.float32), control.astype(np.float32)


def image(index: int, high: bool = False) -> np.ndarray:
    directory = AXIS / ("ground_truth" if high else "low_resolution")
    pixels = cv2.imread(str(directory / f"{index:04}.png"), cv2.IMREAD_COLOR)
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def standardize(x: np.ndarray) -> np.ndarray:
    """Center columns and normalize their spatial L2 norms."""
    centered = x - x.mean(0)
    return centered / np.maximum(np.linalg.norm(centered, axis=0), 1e-10)


def design(fields: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """Normalized descriptors, residuals on nuisance covariates and the nuisance basis."""
    y = standardize(fields[1:-1, 1:-1].reshape(SITES, -1).astype(np.float64))
    c = standardize(controls[1:-1, 1:-1].reshape(SITES, -1).astype(np.float64))
    q, singular, _ = np.linalg.svd(c, full_matrices=False)
    q[:, singular < 1e-6] = 0
    adjusted = standardize(y[:, 4:] - q @ (q.T @ y[:, 4:]))
    return np.concatenate([y, adjusted, q], axis=1).astype(np.float32)


def measure(features: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-image raw and adjusted correlations of pooled [B,32,32,C] activity with [B,900,K] designs to [B,C,16]."""
    x = features[:, 1:-1, 1:-1].reshape(len(features), SITES, -1).float()
    x = x - x.mean(1, keepdim=True)
    norm = x.square().sum(1, keepdim=False)
    products = x.transpose(1, 2) @ target
    raw, adjusted, projected = torch.split(
        products,
        [len(DESCRIPTORS), len(CONTROLLED), target.shape[-1] - len(DESCRIPTORS) - len(CONTROLLED)],
        dim=2,
    )
    residual = (norm - projected.square().sum(2)).clamp_min(1e-10)
    return torch.cat(
        [raw / norm.clamp_min(1e-10).sqrt()[..., None], adjusted / residual.sqrt()[..., None]], -1
    ).clamp(-1, 1)


def first_call(
    probe: Probe, indices: list[int], alternate: bool = False
) -> tuple[torch.Tensor, ...]:
    """Reproduce the sampler's initial standardized [B,48,128,128] noise and [B,48,64,64] source at sigma=1 with null HFF."""
    raw = axis_source(probe, indices)
    stats = probe.predictor.statistics
    source = (raw - stats["center"]) / stats["scale"]
    generator = torch.Generator(device="cuda").manual_seed(71425 if alternate else 0)
    residual = torch.cat(
        [torch.randn((8, c, 128, 128), generator=generator, device="cuda") for c in (32, 16)], 1
    )
    slots = torch.as_tensor(indices, device="cuda") % 8
    hff = torch.zeros(len(indices), device="cuda")
    return residual[slots].bfloat16(), torch.ones_like(hff), source.bfloat16(), hff, hff.bool()


def verify_first(probe: Probe, indices: list[int]) -> None:
    """Confirm all five arguments match the shared four-call sampler at its first evaluation."""
    calls = []

    def capture(module: torch.nn.Module, args: tuple) -> None:
        calls.append(tuple(x.clone() for x in args))

    with probe.predictor.model.register_forward_pre_hook(capture):
        sample(
            probe.predictor.model,
            axis_source(probe, indices),
            probe.predictor.statistics,
            torch.as_tensor(indices, device="cuda") % 8,
        )
    assert len(calls) == 4
    for expected, actual in zip(calls[0], first_call(probe, indices), strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def pool(activation: torch.Tensor) -> torch.Tensor:
    """Spatial means of [B,128,128,C] post-GELU maps to [B,32,32,C]."""
    return functional.avg_pool2d(activation.permute(0, 3, 1, 2), 4).permute(0, 2, 3, 1)


def discover(probe: Probe, indices: list[int], path: Path) -> dict:
    """Search every channel only on the discovery images."""
    model = probe.predictor.model
    shape = (len(model.blocks), model.config.mlp_hidden, len(DESCRIPTORS) + len(CONTROLLED))
    total = torch.zeros(shape, device="cuda")
    squares = torch.zeros_like(total)
    for start in range(0, len(indices), 2):
        probe.yield_device()
        batch = indices[start : start + 2]
        target = torch.as_tensor(
            np.stack([design(*describe(image(i))) for i in batch]), device="cuda"
        )
        layer = 0

        def observe(module: torch.nn.Module, args: tuple) -> None:
            nonlocal layer
            corr = measure(pool(args[0]), target)
            total[layer].add_(corr.sum(0))
            squares[layer].add_(corr.square().sum(0))
            layer += 1

        with ExitStack() as stack:
            for block in model.blocks:
                stack.callback(block.feed_forward_output.register_forward_pre_hook(observe).remove)
            model(*first_call(probe, batch))
        assert layer == len(model.blocks)
        if (start + len(batch)) % 16 == 0:
            torch.cuda.synchronize()
            log("discovery", start + len(batch), "of", len(indices))
    mean = total.cpu().numpy() / len(indices)
    spread = np.maximum(squares.cpu().numpy() / len(indices) - mean**2, 0) ** 0.5
    save(
        path / "search.npz",
        mean=mean,
        spread=spread,
        indices=np.array(indices),
        labels=np.array(DESCRIPTORS + tuple("adjusted_" + name for name in CONTROLLED)),
    )
    choices = []
    for i, name in enumerate(DESCRIPTORS):
        target_column = i if name not in CONTROLLED else i + len(CONTROLLED)
        scores = mean[..., target_column]
        layer, unit = np.unravel_index(abs(scores).argmax(), scores.shape)
        choices.append(
            dict(
                descriptor=name,
                layer=int(layer + 1),
                unit=int(unit + 1),
                name=f"B{layer + 1:02}.N{unit + 1:04}",
                column=target_column,
                discovery=float(scores[layer, unit]),
                raw=float(mean[layer, unit, i]),
            )
        )
        log(name, choices[-1]["name"], "discovery", round(choices[-1]["discovery"], 4))
    result = dict(indices=indices, choices=choices)
    write_json(path / "chosen.json", result)
    return result


class Recorder:
    """Retain selected single-channel activations in descriptor order."""

    def __init__(self, probe: Probe, choices: list[dict], stack: ExitStack) -> None:
        self.channels: dict = {}
        self.maps: list = []
        self.order = []
        for layer, block in enumerate(probe.predictor.model.blocks, 1):
            matched = [i for i, c in enumerate(choices) if c["layer"] == layer]
            if not matched:
                continue
            self.order.extend(matched)
            self.channels[block.feed_forward_output] = torch.tensor(
                [choices[i]["unit"] - 1 for i in matched], device="cuda"
            )
            stack.callback(block.feed_forward_output.register_forward_pre_hook(self.observe).remove)
        self.reorder = torch.as_tensor(np.argsort(self.order), device="cuda")

    def observe(self, module: torch.nn.Module, args: tuple) -> None:
        self.maps.append(args[0].index_select(-1, self.channels[module]))

    def collect(self) -> torch.Tensor:
        """Return [calls,B,128,128,C] signed post-GELU maps."""
        groups = len(self.channels)
        maps = torch.stack(
            [torch.cat(self.maps[i : i + groups], -1) for i in range(0, len(self.maps), groups)]
        )
        self.maps.clear()
        return maps.index_select(-1, self.reorder).float()


def evaluate(
    probe: Probe, indices: list[int], choices: list[dict], path: Path, panel: bool
) -> None:
    """Score selected units on unseen images, with independent noise and circular-shift controls."""
    fields = []
    correlations = []
    shifted = []
    stability = []
    matrices = []
    truth = []
    maps = []
    with ExitStack() as stack:
        recorder = Recorder(probe, choices, stack)
        for start in range(0, len(indices), 2):
            probe.yield_device()
            batch = indices[start : start + 2]
            descriptors = [describe(image(i)) for i in batch]
            fields.append(np.stack([item[0] for item in descriptors]))
            target = torch.as_tensor(
                np.stack([design(*item) for item in descriptors]), device="cuda"
            )
            high = torch.as_tensor(
                np.stack([design(*describe(image(i, True))) for i in batch]), device="cuda"
            )
            if panel:
                sample(
                    probe.predictor.model,
                    axis_source(probe, batch),
                    probe.predictor.statistics,
                    torch.as_tensor(batch, device="cuda") % 8,
                )
            else:
                probe.predictor.model(*first_call(probe, batch))
            recorded = recorder.collect()
            primary = recorded[0]
            probe.predictor.model(*first_call(probe, batch, True))
            alternate = recorder.collect()[0]
            matrix = pool(primary)
            other = pool(alternate)
            values = [matrix, other]
            if panel:
                values.extend([pool(value) for value in recorded[1:]])
            correlations.append(
                torch.stack([measure(value, target) for value in values], 1).cpu().numpy()
            )
            shifted.append(measure(matrix.roll((16, 16), dims=(1, 2)), target).cpu().numpy())
            truth.append(measure(matrix, high).cpu().numpy())
            a, b = [
                functional.normalize(
                    (value - value.mean((1, 2), keepdim=True)).flatten(1, 2), dim=1
                )
                for value in [matrix, other]
            ]
            stability.append((a * b).sum(1).cpu().numpy())
            matrices.append(matrix.cpu().numpy())
            maps.append(recorded.permute(1, 0, 2, 3, 4).half().cpu().numpy())
            if (start + len(batch)) % 32 == 0:
                log("validation", start + len(batch), "of", len(indices))
    output = dict(
        indices=np.array(indices),
        fields=np.concatenate(fields),
        correlations=np.concatenate(correlations),
        shifted=np.concatenate(shifted),
        stability=np.concatenate(stability),
        activity=np.concatenate(matrices),
        maps=np.concatenate(maps),
        truth=np.concatenate(truth),
    )
    save(path, **output)
    for j, choice in enumerate(choices):
        i = choice["column"]
        log(
            choice["descriptor"],
            choice["name"],
            "test",
            output["correlations"][:, :, j, i].mean(0).round(4),
            "shift",
            round(float(output["shifted"][:, j, i].mean()), 4),
            "stability",
            round(float(output["stability"][:, j].mean()), 4),
        )


def transfer(probe: Probe, indices: list[int]) -> None:
    """Measure the same channel indices at another training age using the same test inputs."""
    reference = ROOT / "h20_ema" / "features"
    selection = read_json(reference / "chosen.json")
    assert not set(selection["indices"]) & set(indices)
    choices = selection["choices"]
    assert np.array_equal(indices, np.load(reference / "validation.npz")["indices"])
    values = []
    with ExitStack() as stack:
        recorder = Recorder(probe, choices, stack)
        for start in range(0, len(indices), 2):
            batch = indices[start : start + 2]
            probe.yield_device()
            target = torch.as_tensor(
                np.stack([design(*describe(image(i))) for i in batch]), device="cuda"
            )
            probe.predictor.model(*first_call(probe, batch))
            correlations = measure(pool(recorder.collect()[0]), target)
            values.append(correlations.cpu().numpy())
            if (start + len(batch)) % 32 == 0:
                log("fixed channel evaluation", start + len(batch), "of", len(indices))
    output = np.concatenate(values)
    save(
        probe.output / "transfer.npz",
        indices=np.array(indices),
        names=np.array([c["name"] for c in choices]),
        correlations=output,
    )
    for j, choice in enumerate(choices):
        log(
            choice["descriptor"],
            choice["name"],
            round(float(output[:, j, choice["column"]].mean()), 4),
        )


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    cv2.setNumThreads(1)
    path = probe.output / ("features" if arguments.mode == "main" else "features_" + arguments.mode)
    discovery, validation, _ = axis_groups()
    count = arguments.count or 128
    assert 2 <= count <= 128
    verify_first(probe, discovery[:2])
    if arguments.mode == "transfer":
        transfer(probe, validation[:count])
        return
    selected = read_json(path / "chosen.json")
    if not selected:
        selected = discover(probe, discovery[:count], path)
    assert selected["indices"] == discovery[:count]
    if not (path / "validation.npz").exists():
        evaluate(probe, validation[:count], selected["choices"], path / "validation.npz", False)
    if not (path / "panel.npz").exists():
        evaluate(
            probe, list(FOCUS)[: min(30, count)], selected["choices"], path / "panel.npz", True
        )
