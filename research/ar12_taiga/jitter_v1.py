"""Break the alignment between VGG pooling grids, the patch critic and subpixel output phases."""

from typing import TYPE_CHECKING

import torch
from multitrain_v1 import train as multiscale_train
from reconstruction_v2 import Update
from texture_v1 import Objective
from torch import Tensor, nn

if TYPE_CHECKING:
    from interface import Plan


def offsets(size: int, shift: Tensor) -> Tensor:
    """Convert per-image signed offsets [B] smaller than size to reflected int64 indices [B,size]."""
    indices = torch.arange(size, device=shift.device) + shift[:, None]
    return size - 1 - (indices.abs() - (size - 1)).abs()


def shift_rgb(image: Tensor, translations: Tensor) -> Tensor:
    """Move [B,3,H,W] signed RGB by pixel offsets [B,2] using identical reflected edges for both roles."""
    batch, channels, height, width = image.shape
    y = offsets(height, translations[:, 0])
    x = offsets(width, translations[:, 1])
    index = (width * y[:, :, None] + x[:, None, :]).reshape(batch, -1, 1)
    values = image.permute(0, 2, 3, 1).reshape(batch, -1, channels)
    moved = values.gather(1, index.expand(-1, -1, channels))
    return moved.view(batch, height, width, channels).permute(0, 3, 1, 2)


def phase_error(prediction: Tensor, truth: Tensor, period: int) -> Tensor:
    """Mean absolute zero-DC error over phases in [B,3,H,W] signed RGB with H,W divisible by period."""
    difference = (prediction - truth).unflatten(-2, (-1, period)).unflatten(-1, (-1, period))
    bias = difference.mean((0, 2, 4))
    return (bias - bias.mean((1, 2), keepdim=True)).abs().mean()


class Jitter(nn.Module):
    """Keep pixel supervision registered and change the shared origin of feature losses."""

    def __init__(self, objective: Objective, plan: "Plan") -> None:
        super().__init__()
        self.original = objective
        self.band = objective.band
        self.quantile = objective.quantile
        self.period = 16 if plan.source == "h3" else 8
        self.penalty = plan.options.get("phase", 0.0)
        self.span = plan.options.get("jitter", 16)
        if self.span not in (0, 2, 4, 8, 16, 32):
            raise ValueError(self.span)
        self.register_buffer("active", torch.zeros((), dtype=torch.long, device="cuda"))

    def forward(
        self, result: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Matched signed [B,3,H,W] RGB to feature, generator, discriminator, band and quantile losses."""
        penalty = phase_error(result, image, self.period) * self.penalty if self.penalty else 0.0
        if self.span:
            draws = torch.randint(self.span, (len(result), 2), device=result.device)
            shifts = (draws - self.span // 2) * self.active
            result = shift_rgb(result, shifts)
            image = shift_rgb(image, shifts)
        features, generator, hinge, band, quantile = self.original(result, image)
        return features + penalty, generator, hinge, band, quantile


class JitterUpdate(Update):
    """Switch on random offsets at the first nonzero-LR update, after capture verification."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        self.objective = Jitter(self.objective, plan)
        if hasattr(self.model, "temperature"):
            self.model.temperature.zero_()

    def schedule(self, steps: int, progress: float) -> float:
        self.objective.active.fill_(1)
        if hasattr(self.model, "temperature"):
            self.model.temperature.fill_(self.model.noise)
        return super().schedule(steps, progress)


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=JitterUpdate)
