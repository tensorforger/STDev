"""Sample detector-screened, full-context posterior means and aligned RGB crops."""

import json
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from stdev.paths import TRAINING_DATA_DIRECTORY

if TYPE_CHECKING:
    from interface import Plan

RGB = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_20k"
TAIGA = TRAINING_DATA_DIRECTORY / "taiga_4klsdb_20k"
Batch = tuple[Tensor, Tensor, Tensor]


class Photos:
    """Use pinned staging slots with explicit DMA completion before reusing host memory."""

    def __init__(self, plan: "Plan", count: int = 3) -> None:
        self.rng = np.random.default_rng(plan.seed)
        self.size = plan.crop
        self.batch = plan.batch
        self.stride = 16 if plan.source == "h3" else 8
        self.channels = 24 if plan.source == "h3" else 32
        self.alignment = 64 if plan.network.get("kind") == "window" else 16
        self.alignment = plan.options.get("alignment", self.alignment)
        if self.size % self.alignment or self.size > 1024:
            raise ValueError(plan)
        self.latents = [
            np.load(TAIGA / f"{plan.source}_{i:03d}.npy", mmap_mode="r") for i in range(32)
        ]
        self.rgb = [np.load(RGB / f"{i:03d}.npy", mmap_mode="r") for i in range(32)]
        self.rows = json.loads((TAIGA / "index.json").read_text())
        if len(self.rows) != 19957:
            raise ValueError("Unexpected data audit")
        self.slots = [self.allocate() for _ in range(count)]
        self.events = [torch.cuda.Event() for _ in self.slots]
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.jobs = [self.executor.submit(self.fill, i, False) for i in range(count)]
        self.index = 0

    def allocate(self) -> Batch:
        """Host [B,S,S,3] RGB bytes, [B,C,s,s] crop and [B,C,h,h] full normalized FP16 means."""
        size = self.size // self.stride
        full = 1024 // self.stride
        return (
            torch.empty((self.batch, self.size, self.size, 3), dtype=torch.uint8, pin_memory=True),
            torch.empty(
                (self.batch, self.channels, size, size), dtype=torch.float16, pin_memory=True
            ),
            torch.empty(
                (self.batch, self.channels, full, full), dtype=torch.float16, pin_memory=True
            ),
        )

    def fill(self, index: int, wait: bool) -> None:
        if wait:
            self.events[index].synchronize()
        pixels, local, full = (value.numpy() for value in self.slots[index])
        samples = self.rng.integers(len(self.rows), size=self.batch)
        origins = self.rng.integers((1024 - self.size) // self.alignment + 1, size=(self.batch, 2))
        for item, (sample, (top, left)) in enumerate(
            zip(samples, origins * self.alignment, strict=True)
        ):
            shard, row = self.rows[sample]
            pixels[item] = self.rgb[shard][row, top : top + self.size, left : left + self.size]
            full[item] = self.latents[shard][row]
            y, x = top // self.stride, left // self.stride
            size = self.size // self.stride
            local[item] = full[item, :, y : y + size, x : x + size]

    def load(self, buffers: Batch | None = None) -> Batch:
        """Copy into fixed CUDA buffers matching allocate(), preserving the graph addresses."""
        index = self.index
        self.jobs[index].result()
        host = self.slots[index]
        if buffers is None:
            buffers = tuple(tensor.cuda(non_blocking=True) for tensor in host)
        else:
            for target, source in zip(buffers, host, strict=True):
                target.copy_(source, non_blocking=True)
        self.events[index].record()
        self.jobs[index] = self.executor.submit(self.fill, index, True)
        self.index = (index + 1) % len(self.slots)
        return buffers

    def close(self) -> None:
        self.executor.shutdown(wait=True)


def unpack(batch: Batch) -> Batch:
    """NHWC uint8 pixels and NCHW FP16 crop/frame to signed FP32 RGB and BF16 NCHW latent maps."""
    image, crop, frame = batch
    return (
        image.permute(0, 3, 1, 2).float().div(127.5).sub(1),
        crop.to(dtype=torch.bfloat16, memory_format=torch.channels_last),
        frame.to(dtype=torch.bfloat16, memory_format=torch.channels_last),
    )
