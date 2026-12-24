"""Train a decoder flow against clean raw Ay posterior means at any of the paired sizes."""

import json
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from bounded_v1 import BoundedMixture
from multiscale_v1 import Geometry, Group, Stage, crop_spatial
from multitrain_v1 import train as multiscale_train
from reconstruction_v1 import signature
from torch import Tensor, nn

from stdev.pipelines.taiga.transport import Transport
from stdev.training.ema import ModelEMA

if TYPE_CHECKING:
    from interface import Plan

TAGS = ("loss", "raw_error", "velocity_mae", "sigma", "norm")


class LatentBatch(NamedTuple):
    """Clean FP16 NCHW local target and full source means with [B,2] integer pixel origins."""

    target: Tensor
    full: Tensor
    origins: Tensor


def target_path(path: Path) -> Path:
    """Ay training labels share a native shard's source and row indices."""
    return path.with_name("ay_" + path.name.split("_", 1)[1])


class LatentStage(Stage):
    """Load precomputed targets into the same pinned, double-buffered staging pipeline."""

    def __init__(
        self, plan: "Plan", size: Geometry, shards: list[Group], chances: list[float], seed: int
    ) -> None:
        for group in shards:
            target = target_path(group.latents)
            info = json.loads(target.with_suffix(".json").read_text())
            native = json.loads(group.latents.with_suffix(".json").read_text())
            if info["sha256"] != native["sha256"] or "teacher_sha256" not in info:
                raise ValueError(target)
        super().__init__(plan, size, shards, chances, seed)

    def allocate(self) -> LatentBatch:
        """Pinned FP16 label [B,32,H/8,W/8], full FP16 means and [B,2] origins."""
        size = self.size
        return LatentBatch(
            torch.empty(
                (size.batch, 32, size.crop_height // 8, size.crop_width // 8),
                dtype=torch.float16,
                pin_memory=True,
            ),
            torch.empty(
                (size.batch, self.channels, size.height // self.stride, size.width // self.stride),
                dtype=torch.float16,
                pin_memory=True,
            ),
            torch.empty((size.batch, 2), dtype=torch.long, pin_memory=True),
        )

    def fill(self, index: int, wait: bool) -> list[str]:
        if wait:
            self.events[index].synchronize()
        size = self.size
        target, frame, origins = (value.numpy() for value in self.buffers[index])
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
            top, left = origins[item] // 8
            target[item] = self.mapped(target_path(group.latents))[
                row, :, top : top + size.crop_height // 8, left : left + size.crop_width // 8
            ]
            frame[item] = self.mapped(group.latents)[row]
        return sampled

    def load(self, destination: LatentBatch | None = None) -> LatentBatch:
        """Copy buffers preserving target, full code and origin shapes from LatentBatch."""
        return LatentBatch(*super().load(destination))


class Paired(BoundedMixture):
    stage_type = LatentStage


class FlowUpdate:
    """Predict velocities in the standardized, ridge-centered internal representation."""

    def __init__(self, plan: "Plan") -> None:
        self.plan = plan
        self.model: Transport = (
            plan.build().to(device="cuda", memory_format=torch.channels_last).train()
        )
        self.initial = signature(self.model)
        self.average = ModelEMA(self.model, decay=plan.options.get("ema", 0.98), warmup_updates=12)
        self.rate = torch.zeros((), device="cuda")
        self.active = torch.zeros((), device="cuda")
        self.optimizer = torch.optim.AdamW(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad],
            lr=self.rate,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=True,
            capturable=True,
        )
        self.modules = [self.model]
        self.optimizers = [self.optimizer]

    def schedule(self, steps: int, progress: float) -> float:
        hold = self.plan.options.get("hold", 0.5)
        decay = max(0.05, min(1.0, (1 - progress) / (1 - hold)))
        rate = self.plan.rate * min(1.0, (steps + 8) / self.plan.warmup) * decay
        self.rate.fill_(rate)
        self.active.fill_(1)
        return rate

    def step(self, batch: LatentBatch) -> Tensor:
        """One flow step from matched NCHW posterior means to five detached FP32 diagnostics."""
        self.optimizer.zero_grad(set_to_none=True)
        model = self.model
        target = batch.target.float().contiguous(memory_format=torch.channels_last)
        height, width = target.shape[-2:]
        codes = batch.full.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
        ones = torch.ones(len(codes), device=codes.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            grid = crop_spatial(model.context(codes), batch.origins, height // 2, width // 2, 16)
            shared = model.guidance(grid)
            base = crop_spatial(model.base(codes), batch.origins, height, width, 8)
            residual = ((target - model.center) / model.scale - base.float()) / model.std
            pure = self.plan.options.get("pure", 0.15)
            draw = torch.where(torch.rand_like(ones) < pure, ones, torch.randn_like(ones).sigmoid())
            sigma = 0.5 + self.active * (draw - 0.5)
            noise = torch.randn_like(residual) * self.active
            state = residual.lerp(noise, sigma[:, None, None, None])
            velocity = model.velocity(state, sigma, base, shared)
            difference = velocity - (noise - residual)
            error = difference.square()
            raw = difference * model.std * model.scale
            loss = error.mean()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.predictor.parameters(), 1.0)
        self.optimizer.step()
        return torch.stack(
            (loss, raw.square().mean().sqrt(), difference.abs().mean(), sigma.mean(), norm)
        ).detach()


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=FlowUpdate, dataset=Paired, tags=TAGS)
