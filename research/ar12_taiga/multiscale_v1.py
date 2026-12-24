"""Shape-homogeneous sampling of clean, full-context frames and optional aligned crops."""

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from photos import RGB, TAIGA
from torch import Tensor

from stdev.paths import TRAINING_DATA_DIRECTORY

if TYPE_CHECKING:
    from interface import Plan

MIX = TRAINING_DATA_DIRECTORY / "taiga_mix"
DEFAULT_MIX = {"photos": 0.35, "4klsdb": 0.12, "relaion": 0.30, "danbooru": 0.16, "prism": 0.07}


@dataclass(frozen=True)
class Geometry:
    """Input context and supervised rectangle in pixel units."""

    height: int
    width: int
    crop_height: int
    crop_width: int
    batch: int

    @property
    def label(self) -> str:
        if self.height == self.crop_height and self.width == self.crop_width:
            return f"{self.height}x{self.width}"
        return f"{self.height}x{self.width}_crop_{self.crop_height}x{self.crop_width}"


@dataclass(frozen=True)
class Group:
    """One memory-mapped source shard and its eligible rows."""

    source: str
    pixels: Path
    latents: Path
    rows: list[int]


def groups(plan: "Plan") -> dict[Geometry, list[Group]]:
    """Map source records to batches with roughly constant pixel area per optimizer step."""
    result = defaultdict(list)
    mix = plan.options.get("mix", DEFAULT_MIX)
    if "photos" in mix:
        by_shard = defaultdict(list)
        for shard, row in json.loads((TAIGA / "index.json").read_text()):
            by_shard[shard].append(row)
        if sum(map(len, by_shard.values())) != 19957:
            raise ValueError("Invalid training index")
        base = Geometry(1024, 1024, plan.crop, plan.crop, plan.batch)
        for shard, rows in sorted(by_shard.items()):
            path = RGB / f"{shard:03d}.npy"
            result[base].append(Group("photos", path, TAIGA / f"{plan.source}_{path.name}", rows))
    if set(mix) - {"photos"}:
        pixels = plan.options.get("pixels", 1024**2)
        for record in json.loads((MIX / "index.json").read_text()):
            path = MIX / record["path"]
            source = path.parent.name
            if source not in mix or not record["rows"]:
                continue
            height, width = record["height"], record["width"]
            batch = max(1, round(pixels / (height * width)))
            geometry = Geometry(height, width, height, width, batch)
            latents = path.with_name(path.name.replace("rgb_", plan.source + "_"))
            result[geometry].append(Group(source, path, latents, record["rows"]))
    if set(mix) != {group.source for values in result.values() for group in values}:
        raise ValueError("The selected mixture is incomplete")
    return dict(result)


def weights(
    areas: dict[Geometry, list[Group]], mix: dict[str, float]
) -> dict[Geometry, list[float]]:
    """Assign source probabilities per update, uniform by sample within each source."""
    totals = defaultdict(int)
    for bucket in areas.values():
        for group in bucket:
            totals[group.source] += len(group.rows)
    if abs(sum(mix.values()) - 1) > 1e-6 or min(mix.values()) <= 0:
        raise ValueError(mix)
    return {
        size: [mix[group.source] * len(group.rows) / totals[group.source] for group in bucket]
        for size, bucket in areas.items()
    }


class FrameBatch(NamedTuple):
    """Byte [B,H,W,3] RGB, clean FP16 NCHW full means and [B,2] pixel origins."""

    rgb: Tensor
    full: Tensor
    origins: Tensor


class Stage:
    """Prefetch a single geometry, waiting for completed copies before reusing pinned host memory."""

    def __init__(
        self, plan: "Plan", size: Geometry, shards: list[Group], chances: list[float], seed: int
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.size = size
        self.shards = shards
        self.chances = np.cumsum(chances, dtype=np.float64) / sum(chances)
        self.alignment = plan.options.get("alignment", 64)
        self.channels, self.stride = (24, 16) if plan.source == "h3" else (32, 8)
        if self.alignment % 16 or size.crop_height > size.height or size.crop_width > size.width:
            raise ValueError(size)
        if any(v % 16 for v in (size.height, size.width, size.crop_height, size.crop_width)):
            raise ValueError(size)
        self.frames: dict[Path, np.ndarray] = {}
        self.counts = defaultdict(int)
        self.buffers = [self.allocate() for _ in range(2)]
        self.events = [torch.cuda.Event() for _ in self.buffers]
        self.executor = ThreadPoolExecutor(1)
        self.jobs = [self.executor.submit(self.fill, index, False) for index in range(2)]
        self.position = 0

    def allocate(self) -> FrameBatch:
        """Pinned byte RGB, FP16 means and int64 origins in FrameBatch layout."""
        size = self.size
        return FrameBatch(
            torch.empty(
                (size.batch, size.crop_height, size.crop_width, 3),
                dtype=torch.uint8,
                pin_memory=True,
            ),
            torch.empty(
                (size.batch, self.channels, size.height // self.stride, size.width // self.stride),
                dtype=torch.float16,
                pin_memory=True,
            ),
            torch.empty((size.batch, 2), dtype=torch.long, pin_memory=True),
        )

    def mapped(self, path: Path) -> np.ndarray:
        if path not in self.frames:
            self.frames[path] = np.load(path, mmap_mode="r")
        return self.frames[path]

    def fill(self, index: int, wait: bool) -> list[str]:
        if wait:
            self.events[index].synchronize()
        size = self.size
        rgb, full, origins = (item.numpy() for item in self.buffers[index])
        selected = np.searchsorted(self.chances, self.rng.random(size.batch))
        offsets = (
            (size.height - size.crop_height) // self.alignment + 1,
            (size.width - size.crop_width) // self.alignment + 1,
        )
        origins[:] = self.rng.integers(offsets, size=(size.batch, 2)) * self.alignment
        sampled = []
        for item, choice in enumerate(selected):
            group = self.shards[choice]
            sampled.append(group.source)
            row = group.rows[self.rng.integers(len(group.rows))]
            top, left = origins[item]
            rgb[item] = self.mapped(group.pixels)[
                row, top : top + size.crop_height, left : left + size.crop_width
            ]
            full[item] = self.mapped(group.latents)[row]
        return sampled

    def load(self, destination: FrameBatch | None = None) -> FrameBatch:
        """Copy the next batch to fixed CUDA addresses. Shapes and dtypes follow FrameBatch."""
        index = self.position
        sources = self.jobs[index].result()
        host = self.buffers[index]
        if destination is None:
            destination = FrameBatch(*(value.cuda(non_blocking=True) for value in host))
        else:
            for name in sources:
                self.counts[name] += 1
            for cpu, gpu in zip(host, destination, strict=True):
                gpu.copy_(cpu, non_blocking=True)
        self.events[index].record()
        self.jobs[index] = self.executor.submit(self.fill, index, True)
        self.position = 1 - index
        return destination

    def close(self) -> None:
        self.executor.shutdown(wait=True)


class Mixture:
    """Choose one scale per update according to the requested source mix."""

    def __init__(self, plan: "Plan") -> None:
        areas = groups(plan)
        probabilities = weights(areas, plan.options.get("mix", DEFAULT_MIX))
        self.sizes = list(areas)
        self.thresholds = np.cumsum([sum(probabilities[size]) for size in self.sizes])
        self.thresholds[-1] = 1
        self.rng = np.random.default_rng(plan.seed + 100)
        self.stages = [
            Stage(plan, size, areas[size], probabilities[size], plan.seed + i)
            for i, size in enumerate(self.sizes)
        ]
        self.steps = np.zeros(len(self.sizes), dtype=np.int64)

    def sample(self, count: int) -> list[int]:
        draws = np.searchsorted(self.thresholds, self.rng.random(count))
        self.steps += np.bincount(draws, minlength=len(self.sizes))
        return draws.tolist()

    def close(self) -> dict:
        samples = defaultdict(int)
        counts = {}
        for stage, steps in zip(self.stages, self.steps, strict=True):
            stage.close()
            counts[stage.size.label] = int(steps)
            for name, count in stage.counts.items():
                samples[name] += count
        return dict(updates_per_geometry=counts, samples_per_source=dict(samples))


def crop_spatial(values: Tensor, origins: Tensor, height: int, width: int, stride: int) -> Tensor:
    """Select NHWC-contiguous NCHW crops by pixel origin.

    args:
        values: [B,C,H,W] floating features at given pixel stride
        origins: [B,2] int64 pixel origins, nonnegative and divisible by stride
        height, width: requested crop dimensions in feature cells
    returns:
        crops: [B,C,height,width] with unchanged feature dtype
    """
    batch, channels, rows, columns = values.shape
    if (height, width) == (rows, columns):
        return values
    row = torch.arange(height, device=values.device) * columns
    column = torch.arange(width, device=values.device)
    base = origins[:, 0] // stride * columns + origins[:, 1] // stride
    indices = base[:, None, None] + row[None, :, None] + column[None, None, :]
    source = values.movedim(1, -1).reshape(batch, -1, channels)
    selected = source.gather(1, indices.reshape(batch, -1, 1).expand(-1, -1, channels))
    return selected.view(batch, height, width, channels).movedim(-1, 1)


def unpack_frame(batch: FrameBatch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """FrameBatch to signed FP32 [B,3,H,W], BF16 NCHW local and full codes, int64 [B,2] origins."""
    rgb, latents, origins = batch
    stride = 16 if latents.shape[1] == 24 else 8
    truth = rgb.permute(0, 3, 1, 2).float().div(127.5).sub(1)
    full = latents.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    local = crop_spatial(full, origins, rgb.shape[1] // stride, rgb.shape[2] // stride, stride)
    return truth, local, full, origins
