"""Distill the conditional texture signal using one common random input for teacher and student."""

from typing import TYPE_CHECKING

import torch
from bounded_v1 import BoundedMixture
from bridge_v1 import load_original, transfer
from jitter_v1 import JitterUpdate
from latent_v1 import FlowUpdate
from multiscale_v1 import FrameBatch, crop_spatial, unpack_frame
from multitrain_v1 import train as multiscale_train
from teaching_v1 import teacher_for
from torch import Tensor, nn

from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.transport import Transport

if TYPE_CHECKING:
    from interface import Plan


def reference(plan: "Plan") -> Bridge | Transport:
    """A trained same-family decoder or the released one-call translator."""
    teacher = teacher_for(plan)
    if teacher is None:
        teacher = Bridge(plan.source)
        transfer(teacher, *load_original(plan.source))
        teacher.eval().requires_grad_(False).to(
            device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
        )
    if not isinstance(teacher, (Bridge, Transport)):
        raise ValueError("Teacher must produce raw Ay means")
    del teacher.rgb
    if isinstance(teacher, Transport):
        teacher.calls = plan.options.get("teacher_calls", teacher.calls)
    return teacher


def project(
    model: Bridge | Transport, codes: Tensor, frame: Tensor, origins: Tensor, noise: Tensor
) -> Tensor:
    """Pair the full context with a local window from the native code.

    args:
        codes: local native means [B,C,h,w] in wrapper coordinates
        frame: full-frame native means [B,C,H,W] in the same coordinates
        origins: [B,2] aligned top and left offsets in pixels
        noise: shared FP32 draw [B,32,s*h,s*w], s is 2 for H3 and 1 for FLUX.2
    returns:
        unscaled Ay reconstruction [B,32,s*h,s*w] in FP32
    """
    height, width = (value // 2 for value in noise.shape[-2:])
    if isinstance(model, Bridge):
        region = crop_spatial(model.condition(frame), origins, height, width, 16)
        return model.project(codes, region, noise).float()
    region = crop_spatial(model.context(frame), origins, height, width, 16)
    return model.sample(model.base(codes), model.guidance(region), noise)


def pair(
    student: Bridge, teacher: Bridge | Transport, codes: Tensor, frame: Tensor, origins: Tensor
) -> tuple[Tensor, Tensor]:
    """NCHW local and full means plus [B,2] pixel origins to raw NCHW Ay means and standardized scalar MSE."""
    noise = student.noise_for(codes)
    with torch.no_grad():
        target = project(teacher, codes, frame, origins, noise)
    current = project(student, codes, frame, origins, noise)
    error = (current - target) / (teacher.scale.float() * teacher.std.float()).clamp_min(1e-6)
    return current, error.square().mean()


class Regression(FlowUpdate):
    """Regress the standardized intermediate residual and leave the RGB mapping unchanged."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        self.teacher = reference(plan)
        if any(p.requires_grad for p in self.model.rgb.parameters()):
            raise ValueError("Use tune='bridge' for pure regression")
        self.model.temperature.zero_()

    def schedule(self, steps: int, progress: float) -> float:
        self.model.temperature.fill_(self.model.noise)
        return super().schedule(steps, progress)

    def step(self, batch: FrameBatch) -> Tensor:
        """Paired RGB and native means from FrameBatch to [loss, gradient norm]."""
        self.optimizer.zero_grad(set_to_none=True)
        _, codes, frame, origins = unpack_frame(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            _, loss = pair(self.model, self.teacher, codes, frame, origins)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return torch.stack((loss, norm)).detach()


class Supervised(JitterUpdate):
    """Keep the paired latent anchor while comparing the RGB output directly to real images."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        self.teacher = reference(plan)
        self.anchor = plan.options["anchor"]
        if self.critic is None or self.anchor <= 0:
            raise ValueError("Use RGB critics and a positive anchor")

    def step(self, batch: FrameBatch) -> Tensor:
        """FrameBatch of clean means and byte RGB to nine scalar measurements."""
        self.optimizer.zero_grad(set_to_none=True)
        self.challenger.zero_grad(set_to_none=True)
        image, codes, frame, origins = unpack_frame(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            raw, residual = pair(self.model, self.teacher, codes, frame, origins)
            pixels = self.model.rgb(raw.contiguous(memory_format=torch.channels_last)).float()
            pixel = (pixels - image).abs().mean()
            features, generator, hinge, _, _ = self.objective(pixels, image)
        loss = (
            self.anchor * residual
            + self.plan.options.get("pixel", 1.0) * pixel
            + self.plan.perceptual * features
            + self.adversarial * generator
        )
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        hinge.backward()
        critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.challenger.step()
        self.optimizer.step()
        psnr = -10 * ((pixels.detach() - image).square().mean() / 4).log10()
        return torch.stack(
            (loss, residual, pixel, features, generator, hinge, norm, critic_norm, psnr)
        ).detach()


def train(plan: "Plan", smoke: bool) -> None:
    if plan.options.get("anchor"):
        tags = (
            "loss",
            "residual",
            "l1",
            "features",
            "generator",
            "hinge",
            "norm",
            "critic_norm",
            "psnr",
        )
        operation = Supervised
    else:
        tags = ("loss", "norm")
        operation = Regression
    multiscale_train(plan, smoke, operation=operation, dataset=BoundedMixture, tags=tags)
