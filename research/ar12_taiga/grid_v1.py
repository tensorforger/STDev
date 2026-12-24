"""Compare an additional pixel-aligned critic with the shifted VGG feature objective."""

from typing import TYPE_CHECKING

import torch
from bounded_v1 import BoundedMixture
from jitter_v1 import Jitter, JitterUpdate
from multitrain_v1 import train as multiscale_train
from texture_v1 import adversarial, patch_critic
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.vae.decoder import LocalNorm

if TYPE_CHECKING:
    from interface import Plan


class GridCritic(nn.Module):
    """Expose each subpixel phase to the same filters at every native grid position."""

    def __init__(self, period: int) -> None:
        super().__init__()
        if period not in (8, 16):
            raise ValueError(period)
        self.period = period
        self.body = nn.Sequential(
            nn.Conv2d(3 * period**2, 160, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(160, 128, 3, padding=1),
            LocalNorm(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3, padding=1),
            LocalNorm(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, 3, padding=1),
        )

    def forward(self, image: Tensor) -> Tensor:
        """Signed [B,3,H,W] RGB to unbounded patch logits [B,1,H/P,W/P], P the native period."""
        smooth = functional.avg_pool2d(image, 3, 1, 1, count_include_pad=False)
        residual = (image - smooth).float()
        channels = functional.pixel_unshuffle(residual, self.period)
        energy = channels.square().mean(dim=1, keepdim=True)
        scale = (energy.detach() + 0.02**2).rsqrt()
        return self.body((channels * scale).contiguous(memory_format=torch.channels_last))


class TwoJudges(nn.Module):
    """Keep the VGG distance and feature critics shifted, with a separate aligned discriminator."""

    def __init__(self, original: Jitter, extra: nn.Module, ratio: float) -> None:
        super().__init__()
        self.original = original
        self.extra = extra
        self.ratio = ratio
        self.band = original.band
        self.quantile = original.quantile

    @property
    def active(self) -> Tensor:
        """Scalar flag for the origin shifts, zero during graph preparation."""
        return self.original.active

    def forward(
        self, result: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Matched signed RGB [B,3,H,W] to five scalar feature and critic losses."""
        features, generator, hinge, band, quantiles = self.original(result, image)
        extra, penalty = adversarial(self.extra, result, image)
        return features, generator + self.ratio * extra, hinge + penalty, band, quantiles


class PairedCritics(JitterUpdate):
    """Add one aligned check for periodic output errors under the same adversarial ramp."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        ratio = plan.options["aligned_ratio"]
        if plan.options["critic"] != "features" or not 0 < ratio <= 2:
            raise ValueError("Select VGG feature critics and a positive additional weight")
        kind = plan.options.get("aligned", "grid")
        if kind == "grid":
            extra = GridCritic(16 if plan.source == "h3" else 8)
        elif kind == "rgb":
            extra = patch_critic()
        else:
            raise ValueError(kind)
        extra.to(device="cuda", memory_format=torch.channels_last)
        self.challenger.add_param_group({"params": extra.parameters()})
        self.modules.append(extra)
        self.critic = nn.ModuleList((self.critic, extra))
        self.objective = TwoJudges(self.objective, extra, ratio)


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=PairedCritics, dataset=BoundedMixture)
