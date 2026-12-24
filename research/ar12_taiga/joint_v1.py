"""Supervise the conditional flow and its RGB readout on the same noisy training path."""

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from bounded_v1 import BoundedMixture
from distribution_v1 import Distribution
from jitter_v1 import Jitter, JitterUpdate
from latent_v1 import LatentStage, target_path
from multiscale_v1 import Stage, crop_spatial
from multitrain_v1 import train as multiscale_train
from torch import Tensor, nn

from stdev.pipelines.taiga.transport import Transport

if TYPE_CHECKING:
    from interface import Plan

TAGS = (
    "loss",
    "velocity",
    "l1",
    "features",
    "generator",
    "hinge",
    "norm",
    "critic_norm",
    "psnr",
    "sigma",
    "displacement",
)


class JointBatch(NamedTuple):
    """Matched [B,32,H/8,W/8] FP16 Ay means, full NCHW native means, [B,2] origins and byte BHWC RGB."""

    target: Tensor
    full: Tensor
    origins: Tensor
    rgb: Tensor


class JointStage(LatentStage):
    """Buffer aligned RGB and Ay supervision with one native frame."""

    def allocate(self) -> JointBatch:
        """Pinned JointBatch with 16-bit means and 8-bit RGB for a single crop geometry."""
        size = self.size
        pixels = torch.empty(
            (size.batch, size.crop_height, size.crop_width, 3), dtype=torch.uint8, pin_memory=True
        )
        return JointBatch(*super().allocate(), pixels)

    def fill(self, index: int, wait: bool) -> list[str]:
        if wait:
            self.events[index].synchronize()
        size = self.size
        target, frame, origins, pixels = (v.numpy() for v in self.buffers[index])
        selected = np.searchsorted(self.chances, self.rng.random(size.batch))
        offsets = (
            (size.height - size.crop_height) // self.alignment + 1,
            (size.width - size.crop_width) // self.alignment + 1,
        )
        origins[:] = self.rng.integers(offsets, size=origins.shape) * self.alignment
        sampled = []
        for item, choice in enumerate(selected):
            group = self.shards[choice]
            sampled.append(group.source)
            row = group.rows[self.rng.integers(len(group.rows))]
            top, left = origins[item]
            bottom, right = top + size.crop_height, left + size.crop_width
            pixels[item] = self.mapped(group.pixels)[row, top:bottom, left:right]
            target[item] = self.mapped(target_path(group.latents))[
                row, :, top // 8 : bottom // 8, left // 8 : right // 8
            ]
            frame[item] = self.mapped(group.latents)[row]
        return sampled

    def load(self, destination: JointBatch | None = None) -> JointBatch:
        """Stage the JointBatch on CUDA and exclude the graph warmup from the sample counts."""
        first = destination is None
        if first:
            destination = JointBatch(
                *(torch.empty_like(t, device="cuda") for t in self.buffers[self.position])
            )
        Stage.load(self, destination)
        if first:
            self.counts.clear()
        return destination


class PairedMixture(BoundedMixture):
    stage_type = JointStage


def components(model: Transport, batch: JointBatch) -> tuple[Tensor, Tensor, Tensor]:
    """Full FP16 codes and a local raw target to aligned model inputs.

    Returns:
        base: aligned [B,32,H/8,W/8] standardized means
        shared: [B,D,H/8,W/8] spatial context using global group statistics
        residual: [B,32,H/8,W/8] clean standardized target offset in FP32
    """
    codes = batch.full.to(dtype=model.align.weight.dtype, memory_format=torch.channels_last)
    height, width = batch.target.shape[-2:]
    grid = crop_spatial(model.context(codes), batch.origins, height // 2, width // 2, 16)
    base = crop_spatial(model.base(codes), batch.origins, height, width, 8)
    target = batch.target.float().contiguous(memory_format=torch.channels_last)
    residual = ((target - model.center) / model.scale - base.float()) / model.std
    return base, model.guidance(grid), residual


def reconstruct(
    model: Transport, batch: JointBatch, sigma: Tensor, noise: Tensor, gain: float
) -> tuple[Tensor, Tensor]:
    """Predict a clean RGB endpoint and velocity on the identical interpolation.

    args:
        batch: JointBatch of paired clean means and targets
        sigma: [B] flow time in [0,1]
        noise: [B,32,H/8,W/8] independent FP32 normal samples
        gain: multiplier for RGB gradients into the velocity network
    returns:
        pixels: [B,3,H,W] signed RGB before clamping
        loss: scalar mean squared error in standardized velocity
    """
    base, shared, target = components(model, batch)
    time = sigma[:, None, None, None]
    state = target.lerp(noise, time)
    velocity = model.velocity(state, sigma, base, shared)
    error = (velocity - (noise - target)).square().mean()
    estimate = state - time * velocity
    endpoint = estimate.detach() + gain * (estimate - estimate.detach())
    raw = (base.float() + model.std * endpoint) * model.scale + model.center
    pixels = model.rgb(raw.to(dtype=model.align.weight.dtype, memory_format=torch.channels_last))
    return pixels.float(), error


class JointUpdate(JitterUpdate):
    """Predict the clean endpoint, anchoring image gradients to a paired velocity objective."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        if (
            not isinstance(self.model, Transport)
            or not self.model.predictor.output.weight.requires_grad
        ):
            raise ValueError("Use transport_v2 with gradient_calls=1")
        self.active = torch.zeros((), device="cuda")
        self.pure = plan.options.get("pure", 0.15)
        self.gain = plan.options.get("image_gradient", 0.1)
        self.velocity = plan.options.get("velocity", 0.2)
        self.distribution = None
        if plan.options.get("distribution"):
            self.distribution = Distribution(self.objective.original, plan.options).cuda()
            self.objective = Jitter(self.distribution, plan)
        if (
            not (0 <= self.pure <= 1 and 0 <= self.gain <= 1 and self.velocity > 0)
            or self.critic is None
        ):
            raise ValueError(plan)

    def schedule(self, steps: int, progress: float) -> float:
        self.active.fill_(1)
        if self.distribution is not None:
            self.distribution.moments.active.fill_(1)
        return super().schedule(steps, progress)

    def step(self, batch: JointBatch) -> Tensor:
        """JointBatch of clean native means, Ay targets and byte RGB to eleven detached scalar diagnostics."""
        self.optimizer.zero_grad(set_to_none=True)
        self.challenger.zero_grad(set_to_none=True)
        image = batch.rgb.permute(0, 3, 1, 2).float().div(127.5).sub(1)
        ones = torch.ones(len(image), device=image.device)
        draws = torch.where(
            torch.rand_like(ones) < self.pure, ones, torch.randn_like(ones).sigmoid()
        )
        sigma = 0.5 + self.active * (draws - 0.5)
        noise = torch.randn_like(batch.target, dtype=torch.float32) * self.active
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            pixels, error = reconstruct(self.model, batch, sigma, noise, self.gain)
            pixel = (pixels - image).abs().mean()
            features, generator, hinge, displacement, cosine = self.objective(pixels, image)
        loss = (
            self.velocity * error
            + self.plan.options.get("pixel", 1.0) * pixel
            + self.plan.perceptual * features
            + self.adversarial * generator
            + self.objective.band * displacement
            + self.objective.quantile * cosine
        )
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        hinge.backward()
        critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.challenger.step()
        self.optimizer.step()
        psnr = -10 * ((pixels.detach() - image).square().mean() / 4).log10()
        return torch.stack(
            (
                loss,
                error,
                pixel,
                features,
                generator,
                hinge,
                norm,
                critic_norm,
                psnr,
                sigma.mean(),
                displacement,
            )
        ).detach()


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=JointUpdate, dataset=PairedMixture, tags=TAGS)
