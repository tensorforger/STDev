"""q004. Distinguish spatial exchange from a shared 2×2 offset signal without training."""

import argparse
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import numpy as np
import torch
import torch.nn.functional as functional
from ablate import metrics, reference, replay
from common import Probe, draw, log, mixed_rows, save
from interventions import PHASE_HEADS, PHASE_SET, change
from torch import nn

from stdev.pipelines.ayvae.cache import SOURCES, Row, read_rows
from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.scaling import DATA
from stdev.pipelines.flux2.model import shifted_window_mask, window_partition

EDITS = (
    "zero",
    "self",
    "siblings",
    "uniform",
    "same",
    "opposite",
    "restrict",
    "other_cells",
    "empirical",
    "empirical_same",
    "box3",
    "box5",
    "spaced3",
    "spaced5",
    "mean",
    "mean_phase",
    "mean_cell",
    "additive",
    "drop_phase",
    "drop_cell",
    "fixed_phase",
    "replace_phase",
)
COMPONENTS = ("mean", "phase", "cell", "interaction")
CONTRASTS = ("level", "row", "column", "diagonal")
CONTRAST_EDITS = tuple(f"{action}_{term}" for term in CONTRASTS[1:] for action in ("keep", "drop"))
LOCATIONS = [(int(name[1:3]) - 1, int(name[-2:]) - 1) for name in PHASE_HEADS]
FIRST = min(layer for layer, head in LOCATIONS)


def test_rows() -> list[Row]:
    """Balance a fresh test subset and skip the entire earlier alpha verification split."""
    bank = read_rows(DATA / "test.jsonl")
    sources = []
    for key in SOURCES:
        part = [r for r in bank if r.name == key]
        assert len(part) == 512
        np.random.default_rng(86013).shuffle(part)
        sources.append(part[64:80])
    rows = [r for group in zip(*sources, strict=True) for r in group]
    seen = {r.digest for r in rows}
    assert len(seen) == 64 and not seen & {r.digest for r in mixed_rows()}
    return rows


def decompose(actual: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Factor [B,windows,64 keys,d] into broadcastable [B,windows,4,2,4,2,d] cell and offset terms."""
    values = actual.float().unflatten(2, (4, 2, 4, 2))
    mean = values.mean((1, 2, 3, 4, 5), keepdim=True)
    phase = values.mean((1, 2, 4), keepdim=True) - mean
    cell = values.mean((3, 5), keepdim=True) - mean
    return mean, phase, cell, values - mean - phase - cell


def contrasts(actual: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Split [B,windows,64,d] into a mean and three signed differences per 2×2 source cell."""
    values = actual.float().unflatten(2, (4, 2, 4, 2))
    level = values.mean((3, 5), keepdim=True)
    row = values.mean(5, keepdim=True) - level
    column = values.mean(3, keepdim=True) - level
    return level, row, column, values - level - row - column


def change_contrast(actual: torch.Tensor, method: str) -> torch.Tensor:
    """Keep the cell mean and one or two of the three contrasts, preserving [B,windows,64,d]."""
    action, term = method.split("_")
    parts = contrasts(actual)
    selected = parts[CONTRASTS.index(term)]
    if action == "keep":
        result = (parts[0] + selected).expand_as(parts[-1])
    elif action == "drop":
        result = actual.float().reshape_as(parts[-1]) - selected
    else:
        raise ValueError(action)
    return result.reshape_as(actual).to(actual.dtype)


def response(actual: torch.Tensor, method: str, prototype: torch.Tensor) -> torch.Tensor:
    """Modify terms of [B,windows,64,d] head outputs, with an external centered [2,2,d] prototype."""
    mean, phase, cell, interaction = decompose(actual)
    fixed = prototype[None, None, None, :, None]
    terms = {
        "mean": (mean,),
        "mean_phase": (mean, phase),
        "mean_cell": (mean, cell),
        "additive": (mean, phase, cell),
        "drop_phase": (mean, cell, interaction),
        "drop_cell": (mean, phase, interaction),
        "fixed_phase": (mean, fixed),
        "replace_phase": (mean, fixed, cell, interaction),
    }
    result = sum(terms[method]).expand_as(interaction)
    return result.reshape_as(actual).to(actual.dtype)


def local_pool(grid: torch.Tensor, side: int, spacing: int) -> torch.Tensor:
    """Average [B,H,W,d] values at valid positions of a centered side² grid, spacing one or two."""
    batch, height, width, dim = grid.shape
    cells = grid.reshape(batch, height // spacing, spacing, width // spacing, spacing, dim)
    planes = cells.permute(0, 2, 4, 5, 1, 3).reshape(
        batch * spacing**2, dim, height // spacing, width // spacing
    )
    pooled = functional.avg_pool2d(
        planes.float(), side, stride=1, padding=side // 2, count_include_pad=False
    )
    output = pooled.reshape(batch, spacing, spacing, dim, height // spacing, width // spacing)
    return output.permute(0, 4, 1, 5, 2, 3).reshape_as(grid).to(grid.dtype)


def mix(source: torch.Tensor, method: str, shift: int, average: torch.Tensor) -> torch.Tensor:
    """Edit shifted [B,H,W,d] projected values using [64,64] mean attention, returning [B,windows,64,d]."""
    _, height, width, _ = source.shape
    if method.startswith(("box", "spaced")):
        real = source.roll((shift, shift), (1, 2)) if shift else source
        pooled = local_pool(real, int(method[-1]), 2 if method.startswith("spaced") else 1)
        return window_partition(pooled.roll((-shift, -shift), (1, 2)) if shift else pooled)
    value = window_partition(source)
    if method == "self":
        return value
    if method == "siblings":
        cells = value.float().unflatten(2, (4, 2, 4, 2))
        return cells.mean((3, 5), keepdim=True).expand_as(cells).reshape_as(value).to(value.dtype)
    valid = (
        shifted_window_mask(height, width, shift, source.device)
        if shift
        else torch.ones((1, 64, 64), dtype=torch.bool, device=source.device)
    )
    weights = average if method.startswith("empirical") else torch.ones_like(average)
    if method in ("other_cells", "empirical_same"):
        keys = torch.arange(64, device=source.device)
        offset = 2 * (keys // 8 % 2) + keys % 2
        valid = valid & (offset[:, None] == offset[None, :])
        if method == "other_cells":
            valid = valid & (keys[:, None] != keys[None, :])
    kernel = weights[None] * valid
    return ((kernel / kernel.sum(-1, keepdim=True)) @ value.float()).to(source.dtype)


class HeadEdit:
    """Edit one head after observing the actual attention output on its current inputs."""

    def __init__(
        self, index: int, method: str, average: torch.Tensor | None, prototype: torch.Tensor | None
    ) -> None:
        """Use optional bank of [7,64,64] attention maps and [7,2,2,64] calibrated offsets."""
        self.index = index
        self.method = method
        self.average = average
        self.prototype = prototype
        self.layer, self.head = LOCATIONS[index]
        self.section = slice(64 * self.head, 64 * (self.head + 1))
        self.offset = None
        self.powers = None
        self.replacement = None

    def attach(self, stack: ExitStack, model: AyUpscaler) -> None:
        block = model.blocks[self.layer]
        assert block.head_dim == 64 and block.shift in (0, 4)
        if self.method in (
            "self",
            "siblings",
            "other_cells",
            "empirical",
            "empirical_same",
            "box3",
            "box5",
            "spaced3",
            "spaced5",
        ):

            def project(module: nn.Module, args: tuple, projected: torch.Tensor) -> None:
                """Project shifted [B,H,W,3D] to a fixed mixture for the selected value slice."""
                self.replacement = mix(
                    projected.chunk(3, -1)[2][..., self.section],
                    self.method,
                    block.shift,
                    self.average[self.index],
                )

            stack.callback(block.qkv.register_forward_hook(project).remove)
        stack.callback(
            block.attention_output.register_forward_pre_hook(self.before_projection).remove
        )

    def before_projection(self, module: nn.Module, args: tuple) -> tuple[torch.Tensor] | None:
        """Record or replace a [B,windows,64,64] slice of the [B,windows,64,1152] input."""
        value = args[0]
        target = value[..., self.section]
        if self.method in ("observe", "observe_contrasts"):
            components = decompose(target)
            if self.method == "observe_contrasts":
                self.powers = torch.stack([c.square().mean() for c in contrasts(target)])
                return None
            self.powers = torch.stack([c.square().mean() for c in components])
            self.offset = components[1].reshape(2, 2, 64)
            return None
        result = value.clone()
        replacement = self.replacement
        if self.method in CONTRAST_EDITS:
            replacement = change_contrast(target, self.method)
        if replacement is None:
            replacement = response(target, self.method, self.prototype[self.index])
        result[..., self.section].copy_(replacement)
        self.replacement = None
        return (result,)


@contextmanager
def edit(
    model: AyUpscaler,
    method: str,
    average: torch.Tensor | None = None,
    prototype: torch.Tensor | None = None,
) -> Iterator[list[HeadEdit]]:
    """Change all seven heads, given [7,64,64] fixed weights and [7,2,2,64] phase offsets."""
    with ExitStack() as stack:
        edits = []
        if method in ("zero", "same", "opposite", "uniform", "restrict"):
            stack.enter_context(change(model, PHASE_SET, method))
        else:
            for index in range(len(LOCATIONS)):
                unit = HeadEdit(index, method, average, prototype)
                unit.attach(stack, model)
                edits.append(unit)
        yield edits


def calibrate(probe: Probe) -> torch.Tensor:
    """Average the zero-mean offsets of 96 calibration images, returning [7,2,2,64] vectors."""
    path = probe.output / "offsets" / "calibration.npz"
    rows = mixed_rows()[512:608]
    if not path.exists():
        offsets = []
        for row in rows:
            probe.yield_device()
            sample = draw(probe, row)
            with edit(probe.predictor.model, "observe") as units:
                probe.predictor.model(*(x[:1] for x in sample.inputs))
            offsets.append(torch.stack([unit.offset for unit in units]).cpu().numpy())
        save(
            path,
            rows=np.array([r.digest for r in rows]),
            offsets=np.stack(offsets),
            heads=np.array(PHASE_HEADS),
        )
    with np.load(path) as bank:
        np.testing.assert_array_equal(bank["rows"], [r.digest for r in rows])
        np.testing.assert_array_equal(bank["heads"], PHASE_HEADS)
        return torch.tensor(bank["offsets"].mean(0), device="cuda")


def run(probe: Probe, arguments: argparse.Namespace) -> None:
    """Test collectively replacing the seven routes on matched whole images."""
    model = probe.predictor.model
    if arguments.mode == "main":
        prototype = calibrate(probe)
        with np.load(probe.output / "attention_main.npz") as bank:
            maps = bank["maps"]
            average = torch.tensor(
                np.stack([maps[layer, head] for layer, head in LOCATIONS]), device="cuda"
            )
        log("calibrated 96 offset templates")
        folder, observation, names, columns = "offsets", "observe", EDITS, COMPONENTS
    elif arguments.mode == "contrasts":
        prototype = average = None
        folder, observation = "contrasts", "observe_contrasts"
        names, columns = CONTRAST_EDITS, CONTRASTS
    else:
        raise ValueError(arguments.mode)
    for index, row in enumerate(test_rows()[: arguments.count]):
        path = probe.output / folder / f"batch_{index:04d}.npz"
        if path.exists():
            with np.load(path) as data:
                np.testing.assert_array_equal(data["names"], names)
            continue
        probe.yield_device()
        sample = draw(probe, row)
        inputs = tuple(x[:1] for x in sample.inputs)
        label = sample.label[:1]
        observed = {}
        with edit(model, observation) as units:
            baseline, cache, _ = reference(model, inputs)
            if observation == "observe":
                observed["offsets"] = torch.stack([u.offset for u in units]).cpu().numpy()[None]
            powers = torch.stack([u.powers for u in units])
        baseline = baseline.float()
        noisy, sigma, _, _, mask = inputs
        linear = (
            noisy.float()
            * ((2 * sigma - 1) / (sigma.square() + (1 - sigma).square()))[:, None, None, None]
        )
        references = torch.stack([(v - label).square().mean((2, 3)) for v in (baseline, linear)], 1)
        if index == 0:
            torch.testing.assert_close(
                baseline, replay(model, cache, FIRST).float(), rtol=0, atol=0
            )
        result = []
        for i, method in enumerate(names):
            if i % 3 == 0:
                probe.yield_device()
            with edit(model, method, average, prototype):
                value = replay(model, cache, FIRST)
                if index == 0:
                    torch.testing.assert_close(value, model(*inputs), rtol=0, atol=0)
            result.append(metrics(value, baseline, label))
        save(
            path,
            rows=np.array([row.digest]),
            names=np.array(names),
            sources=np.array([row.name]),
            variants=np.array([row.variant]),
            columns=np.array(columns),
            sigma=sigma.cpu().numpy(),
            mask=mask.cpu().numpy(),
            references=references.cpu().numpy(),
            sizes=np.array([(row.height, row.width)]),
            results=torch.stack(result, 1).cpu().numpy(),
            **observed,
            powers=powers.cpu().numpy()[None],
        )
        if (index + 1) % 8 == 0:
            log(folder, index + 1, "of 64")
