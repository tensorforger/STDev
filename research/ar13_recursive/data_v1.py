"""Paired full native frames and aligned RGB(A) supervision from the screened pools."""

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from inputs import MIX, TRAIN, filename
from interface import Plan
from torch import Tensor


@lru_cache(maxsize=900)
def read(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r")


@lru_cache(maxsize=3)
def index(side: int) -> list:
    return json.loads((TRAIN / f"{side}.json").read_text())


@dataclass(frozen=True)
class Geometry:
    """One captured step, including the size seen by the source encoder."""

    side: int
    factor: int
    crop: int
    batch: int
    alpha: bool
    mode: str

    @property
    def label(self) -> str:
        return (
            f"{self.mode}_{self.side}_{self.factor}x_{self.crop}_{'rgba' if self.alpha else 'rgb'}"
        )

    @property
    def crop_height(self) -> int:
        return self.crop

    @property
    def crop_width(self) -> int:
        return self.crop


@dataclass(frozen=True)
class Pool:
    """An ordered group of input means paired to one crop distribution."""

    source: str
    size: Geometry
    weight: float
    pixels: str
    codes: Path
    limit: int | None = None

    def target(self, row: int) -> np.ndarray:
        """Original uint8 HWC RGB(A), preserving the exact center of each aligned crop."""
        if self.pixels == "rgba" or self.size.side != int(self.pixels):
            return read(filename(TRAIN, self.pixels, self.size.side))[row]
        name, i, x, y, _ = index(self.size.side)[row]
        return read(MIX / name)[i, y : y + self.size.side, x : x + self.size.side]


def groups(plan: Plan) -> list[Pool]:
    """Bind repeatable mixtures of matched means, translated inputs and direct Ay controls."""
    pools = []
    settings = plan.options
    spec = settings.get("scales", {"1024": 0.6, "768": 0.25, "512": 0.15})
    modes = settings.get(
        "modes", {"translate": 1.0} if plan.task == "translator" else {"single": 1.0}
    )
    for mode, mode_weight in modes.items():
        factor = {"translate": 1, "single": 2, "recursive": 4, "project": 4, "replay": 2}[mode]
        variants = settings.get("sources", {plan.source: 1.0})
        if mode == "translate":
            variants = {plan.source: 1.0}
        selections = spec if mode != "translate" else settings.get("translation_scales", spec)
        for key, quota in selections.items():
            if not quota or not mode_weight:
                continue
            alpha = key == "rgba"
            side = 512 if alpha else int(key)
            origin = str(side) if not alpha else "rgba"
            resolution = side // factor
            crop = min(plan.crop, side)
            if crop % 256:
                raise ValueError("The pretrained DINO loss takes multiples of 256")
            size = Geometry(side, factor, crop, plan.batch, alpha, mode)
            if alpha:
                variants_for_side = settings.get("alpha_sources", {plan.source: 1.0})
            else:
                variants_for_side = variants
            for source, probability in variants_for_side.items():
                if not probability:
                    continue
                weight = (
                    mode_weight
                    * quota
                    * probability
                    / sum(variants_for_side.values())
                    / sum(selections.values())
                )
                codes = filename(TRAIN, source + "_" + origin, resolution)
                limit = None
                if settings.get("aligned_prefix") and not alpha:
                    limit = {1024: 2048, 768: 2048, 512: 4096}[side]
                pools.append(Pool(source, size, weight, origin, codes, limit))
    return pools


@dataclass
class Batch:
    """Full FP16 NCHW means, byte NHWC target and [B,2] int64 origins in target pixels."""

    size: Geometry
    codes: Tensor
    image: Tensor
    origins: Tensor


class Stage:
    """Overlap pinned crop gathering with CUDA work while protecting in-flight transfers."""

    def __init__(self, size: Geometry, pools: list[Pool], seed: int) -> None:
        self.size = size
        self.pools = pools
        self.arrays = [read(pool.codes) for pool in pools]
        shape = self.arrays[0].shape[1:]
        if any(array.shape[1:] != shape or array.dtype != np.float16 for array in self.arrays):
            raise ValueError(
                [(p.codes, a.shape, a.dtype) for p, a in zip(pools, self.arrays, strict=True)]
            )
        self.bounds = np.cumsum([p.weight for p in pools])
        self.bounds /= self.bounds[-1]
        self.rng = np.random.default_rng(seed)
        self.counts = Counter()
        self.position = 0
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.buffers = [
            Batch(
                size,
                torch.empty((size.batch, *shape), dtype=torch.float16, pin_memory=True),
                torch.empty(
                    (size.batch, size.crop, size.crop, 4 if size.alpha else 3),
                    dtype=torch.uint8,
                    pin_memory=True,
                ),
                torch.empty((size.batch, 2), dtype=torch.long, pin_memory=True),
            )
            for _ in range(4)
        ]
        self.jobs = [self.pool.submit(self.fill, buffer, None) for buffer in self.buffers]

    def fill(self, buffer: Batch, done: torch.cuda.Event | None) -> list[str]:
        if done is not None:
            done.synchronize()
        origins = (
            self.rng.integers(
                0, (self.size.side - self.size.crop) // 64 + 1, size=(self.size.batch, 2)
            )
            * 64
        )
        buffer.origins.numpy()[:] = origins
        keys = []
        for sample, (y, x) in enumerate(origins):
            choice = self.bounds.searchsorted(self.rng.random())
            item = self.pools[choice]
            array = self.arrays[choice]
            row = self.rng.integers(min(len(array), item.limit or len(array)))
            buffer.codes[sample].numpy()[:] = array[row]
            target = item.target(row)
            buffer.image[sample].numpy()[:] = target[y : y + self.size.crop, x : x + self.size.crop]
            keys.append(item.source)
        return keys

    def load(self, destination: Batch | None = None) -> Batch:
        i = self.position
        keys = self.jobs[i].result()
        host = self.buffers[i]
        if destination is None:
            destination = Batch(
                self.size,
                host.codes.cuda(non_blocking=True),
                host.image.cuda(non_blocking=True),
                host.origins.cuda(non_blocking=True),
            )
        else:
            self.counts.update(keys)
            destination.codes.copy_(host.codes, non_blocking=True)
            destination.image.copy_(host.image, non_blocking=True)
            destination.origins.copy_(host.origins, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self.jobs[i] = self.pool.submit(self.fill, host, event)
        self.position = (i + 1) % len(self.buffers)
        return destination

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        for job in self.jobs:
            job.result()


class Mixture:
    """Sample a graph by objective and scale, then independently sample an input per image."""

    def __init__(self, plan: Plan, pools: list[Pool] | None = None) -> None:
        collections = defaultdict(list)
        for item in groups(plan) if pools is None else pools:
            collections[item.size].append(item)
        self.sizes = list(collections)
        self.stages = [
            Stage(size, collections[size], plan.seed + i) for i, size in enumerate(self.sizes)
        ]
        self.boundaries = np.cumsum([sum(p.weight for p in c) for c in collections.values()])
        self.boundaries /= self.boundaries[-1]
        self.rng = np.random.default_rng(plan.seed + 100)
        self.steps = Counter()

    def sample(self, count: int) -> list[int]:
        choices = self.boundaries.searchsorted(self.rng.random(count)).tolist()
        self.steps.update(self.sizes[i].label for i in choices)
        return choices

    def close(self) -> dict:
        for stage in self.stages:
            stage.close()
        return dict(
            steps_per_bucket=dict(self.steps),
            samples_per_input=dict(sum((s.counts for s in self.stages), Counter())),
        )
