"""Keep perceptual and distribution targets real while changing conditional pixel supervision."""

from typing import TYPE_CHECKING

import torch
from bounded_v1 import BoundedMixture
from distribution_v1 import MEASUREMENTS, DistributionUpdate
from energy_v1 import half_distance
from grid_v1 import GridCritic, TwoJudges
from multiscale_v1 import FrameBatch, unpack_frame
from multitrain_v1 import train as multiscale_train
from teaching_v1 import render, teacher_for
from torch import Tensor, nn

if TYPE_CHECKING:
    from interface import Plan

TAGS = (*MEASUREMENTS, "alternative_l1", "edge_l1", "conditional")


def edges(prediction: Tensor, reference: Tensor) -> Tensor:
    """Mean absolute horizontal and vertical gradient differences for paired signed RGB [B,3,H,W]."""
    difference = prediction - reference
    horizontal = (difference[..., 1:] - difference[..., :-1]).abs().mean()
    vertical = (difference[..., 1:, :] - difference[..., :-1, :]).abs().mean()
    return 0.5 * (horizontal + vertical)


def conditional(
    prediction: Tensor,
    image: Tensor,
    alternative: Tensor | None,
    fraction: float,
    spread: float,
    gradient: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Use a teacher or an independent sample as an additional pixel-level target.

    args:
        prediction: differentiable signed RGB [B,3,H,W]
        image: matching true signed RGB [B,3,H,W]
        alternative: detached teacher or independent sample of the same shape and scale
        fraction: share of pixel supervision using a frozen teacher
        spread: strength of the independent-sample term of a marginal energy score
        gradient: weight of teacher edge reconstruction
    returns:
        scalar objective, reference L1, alternate L1 and edge L1
    """
    if min(fraction, spread, gradient) < 0 or max(fraction, spread) > 1:
        raise ValueError((fraction, spread, gradient))
    if spread and (fraction or gradient):
        raise ValueError("Use a frozen teacher or an independent draw")
    l1 = (prediction - image).abs().mean()
    if alternative is None:
        if fraction or spread or gradient:
            raise ValueError("An auxiliary target is required")
        return l1, l1, l1.new_zeros(()), l1.new_zeros(())
    if alternative.requires_grad or alternative.shape != prediction.shape:
        raise ValueError("Use a matching detached target")
    distance = (prediction - alternative).abs().mean()
    edge = edges(prediction, alternative) if gradient else l1.new_zeros(())
    value = (1 - fraction) * l1 + fraction * distance + gradient * edge
    if spread:
        value = value - spread * half_distance(distance)
    return value, l1, distance, edge


class GuidedUpdate(DistributionUpdate):
    """Detach a second draw or a frozen teacher and train against real RGB feature statistics."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        self.teacher = teacher_for(plan)
        self.fraction = plan.options.get("teacher_fraction", 0.0)
        self.gradient = plan.options.get("teacher_edges", 0.0)
        self.spread = plan.options.get("rgb_spread", 0.0)
        self.pixel = plan.options.get("pixel", 1.0)
        if self.teacher is not None:
            if self.spread or getattr(self.teacher, "noise", 0) != 0:
                raise ValueError("Use a deterministic teacher for pixel supervision")
        elif self.fraction or self.gradient:
            raise ValueError("Missing decoder teacher")
        if self.spread and getattr(self.model, "noise", 0) <= 0:
            raise ValueError("Independent draws require a stochastic decoder")
        if self.critic is None:
            raise ValueError("Use a critic")
        if ratio := plan.options.get("aligned_ratio", 0.0):
            if not 0 < ratio <= 2:
                raise ValueError(ratio)
            extra = GridCritic(16 if plan.source == "h3" else 8)
            extra.to(device="cuda", memory_format=torch.channels_last)
            self.challenger.add_param_group({"params": extra.parameters()})
            self.modules.append(extra)
            self.critic = nn.ModuleList((self.critic, extra))
            self.objective = TwoJudges(self.objective, extra, ratio)

    def step(self, batch: FrameBatch) -> Tensor:
        """FrameBatch with clean full-frame codes to 13 scalar metrics including both target distances."""
        self.optimizer.zero_grad(set_to_none=True)
        self.challenger.zero_grad(set_to_none=True)
        image, codes, frame, origins = unpack_frame(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            other = None
            with torch.no_grad():
                if self.teacher is not None:
                    other = render(self.teacher, codes, frame, origins).clamp(-1, 1)
                elif self.spread:
                    other = render(self.model, codes, frame, origins)
            prediction = render(self.model, codes, frame, origins)
            pixel, original, distance, edge = conditional(
                prediction,
                image,
                other,
                self.fraction,
                self.spread,
                self.gradient,
            )
            features, generator, hinge, distribution, cosine = self.objective(prediction, image)
        loss = (
            self.pixel * pixel
            + self.plan.perceptual * features
            + self.adversarial * generator
            + self.objective.band * distribution
            + self.objective.quantile * cosine
        )
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        hinge.backward()
        critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.challenger.step()
        self.optimizer.step()
        psnr = -10 * ((prediction.detach() - image).square().mean() / 4).log10()
        return torch.stack(
            (
                loss,
                original,
                features,
                distribution,
                cosine,
                generator,
                hinge,
                norm,
                critic_norm,
                psnr,
                distance,
                edge,
                pixel,
            )
        ).detach()


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=GuidedUpdate, dataset=BoundedMixture, tags=TAGS)
