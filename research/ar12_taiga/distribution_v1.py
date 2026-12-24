"""VGG or DINOv2 representation matching in the direct decoder objective."""

from typing import TYPE_CHECKING

import torch
from bounded_v1 import BoundedMixture
from jitter_v1 import Jitter
from moments_v1 import Moments
from multitrain_v1 import train as multiscale_train
from reconstruction_v2 import TAGS, Update
from teaching_v1 import Semantic
from texture_v1 import Objective
from torch import Tensor, nn
from torch.nn import functional
from torchmetrics.functional.image.lpips import _normalize_tensor

if TYPE_CHECKING:
    from interface import Plan

MEASUREMENTS = (*TAGS[:3], "displacement", "dino_distance", *TAGS[5:])


def groups(features: Tensor, width: int) -> Tensor:
    """Contiguous groups of [B,N,C] unit-normalized features to [C/D,B*N,D] in channel RMS units."""
    channels = features.shape[-1]
    return features.reshape(-1, channels // width, width).transpose(0, 1) * channels**0.5


class Distribution(nn.Module):
    """Reuse perceptual features or match frozen patch tokens at four depths."""

    def __init__(self, original: Objective, options: dict) -> None:
        super().__init__()
        self.base = original
        if self.base.band or self.base.quantile:
            raise ValueError(
                "Select the distribution comparison separately from wavelet and quantile errors"
            )
        self.kind = options.get("representation", "vgg")
        self.band = options.get("distribution", 0.0)
        self.quantile = options.get("dino", 0.0)
        self.width = options.get("group_width", 64)
        if self.width not in (16, 32, 64, 128) or self.kind not in ("vgg", "dino"):
            raise ValueError((self.width, self.kind))
        self.semantic = Semantic() if self.kind == "dino" or self.quantile else None
        channels = 128 + 256 + 512 if self.kind == "vgg" else 4 * 384
        self.moments = Moments(
            channels // self.width,
            self.width,
            decay=options.get("moment_decay", 0.97),
            ridge=options.get("ridge", 0.05),
        )
        self.calls: list[Tensor] = []
        if self.kind == "vgg" and self.band:
            for i in (2, 3, 4):
                getattr(self.base.perceptual.net, f"slice{i}").register_forward_hook(self.record)

    def record(self, module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        """Tap the paired VGG hidden feature [B,C,H,W] in forward order."""
        self.calls.append(output)

    def vgg(self, position: int) -> Tensor:
        """All three depths pooled at stride 8. Return [K,N,D] with N equal to total spatial sites."""
        selected = self.calls[position::2]
        if len(selected) != 3:
            raise RuntimeError("Expected three paired VGG activations")
        output = []
        for level, scale in zip(selected, (4, 2, 1), strict=True):
            values = _normalize_tensor(level)
            if scale > 1:
                values = functional.avg_pool2d(values, scale)
            output.append(groups(values.flatten(2).transpose(1, 2), self.width))
        return torch.cat(output, 0)

    def forward(
        self, result: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Paired signed RGB [B,3,H,W] to perceptual, generator, critic, displacement and token losses."""
        self.calls.clear()
        feature, gen, critic, displacement, cosine = self.base(result, image)
        if self.band and self.kind == "vgg":
            x, y = self.vgg(0), self.vgg(1)
            self.calls.clear()
            displacement = (self.moments(x, y) + 1e-5).sqrt()
        if self.semantic is not None:
            first = self.semantic.patches(result)
            second = self.semantic.patches(image)
            cosine = torch.stack(
                [1 - (x * y).sum(-1).mean() for x, y in zip(first, second, strict=True)]
            ).mean()
            if self.band and self.kind == "dino":
                x = torch.cat([groups(item, self.width) for item in first], 0)
                y = torch.cat([groups(item, self.width) for item in second], 0)
                displacement = (self.moments(x, y) + 1e-5).sqrt()
        return feature, gen, critic, displacement, cosine


class DistributionUpdate(Update):
    """Activate moving moments only after the zero-rate graph comparisons."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        self.distribution = Distribution(self.objective, plan.options).cuda()
        self.objective = Jitter(self.distribution, plan)
        if hasattr(self.model, "temperature"):
            self.model.temperature.zero_()

    def schedule(self, steps: int, progress: float) -> float:
        self.distribution.moments.active.fill_(1)
        self.objective.active.fill_(1)
        if hasattr(self.model, "temperature"):
            self.model.temperature.fill_(self.model.noise)
        return super().schedule(steps, progress)


def train(plan: "Plan", smoke: bool) -> None:
    if "jitter" not in plan.options:
        raise ValueError("Specify the training-only feature shift span or zero")
    multiscale_train(
        plan, smoke, operation=DistributionUpdate, dataset=BoundedMixture, tags=MEASUREMENTS
    )
