"""An extra hinge head on the four DINOv2-S maps already used for running moments."""

from typing import TYPE_CHECKING

import torch
from bounded_v1 import BoundedMixture
from distribution_v1 import MEASUREMENTS, Distribution, DistributionUpdate, groups
from multitrain_v1 import train as multiscale_train
from texture_v1 import adversarial
from torch import Tensor, nn

from stdev.pipelines.vae.decoder import LocalNorm

if TYPE_CHECKING:
    from interface import Plan


def maps(layers: tuple[Tensor, ...]) -> Tensor:
    """Stack four [B,256,384] unit token maps into [B,1536,16,16] in channel RMS units."""
    if len(layers) != 4 or any(layer.shape[1:] != (256, 384) for layer in layers):
        raise ValueError("Expected DINOv2-S patch tokens at 224²")
    features = torch.cat(layers, dim=-1) * 384**0.5
    return features.unflatten(1, (16, 16)).movedim(-1, 1)


def token_critic() -> nn.Sequential:
    """Predict one hinge logit at each patch position from all four depths and its neighbors."""
    return nn.Sequential(
        nn.Conv2d(1536, 128, 1),
        nn.LeakyReLU(0.2),
        nn.Conv2d(128, 128, 3, padding=1),
        LocalNorm(128),
        nn.LeakyReLU(0.2),
        nn.Conv2d(128, 96, 3, padding=1),
        LocalNorm(96),
        nn.LeakyReLU(0.2),
        nn.Conv2d(96, 1, 1),
    )


class TokenLoss(nn.Module):
    """Share one frozen feature pass across moments, cosine distance and local discrimination."""

    def __init__(self, previous: Distribution, extra: nn.Module, ratio: float) -> None:
        super().__init__()
        if not previous.band or previous.kind != "dino" or not 0 < ratio <= 2:
            raise ValueError("Use running DINOv2 statistics and a positive token critic ratio")
        self.previous = previous
        self.extra = extra
        self.ratio = ratio

    def forward(
        self, result: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Matched [B,3,H,W] shifted signed RGB to perceptual, generator, hinge, moment and cosine losses."""
        previous = self.previous
        feature, generator, hinge, _, _ = previous.base(result, image)
        first, second = previous.semantic.patches(result), previous.semantic.patches(image)
        cosine = torch.stack(
            [1 - (x * y).sum(-1).mean() for x, y in zip(first, second, strict=True)]
        ).mean()
        x = torch.cat([groups(item, previous.width) for item in first], 0)
        y = torch.cat([groups(item, previous.width) for item in second], 0)
        distance = (previous.moments(x, y) + 1e-5).sqrt()
        extra, penalty = adversarial(self.extra, maps(first), maps(second))
        return feature, generator + self.ratio * extra, hinge + penalty, distance, cosine


class TokenUpdate(DistributionUpdate):
    """Use the VGG adversarial ramp and a fixed relative generator weight for the new head."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        if self.critic is None or plan.options.get("critic") != "features":
            raise ValueError("Use VGG critics and DINOv2 statistics")
        extra = token_critic().to(device="cuda", memory_format=torch.channels_last)
        self.challenger.add_param_group({"params": extra.parameters()})
        self.modules.append(extra)
        self.critic = nn.ModuleList((self.critic, extra))
        self.objective.original = TokenLoss(self.distribution, extra, plan.options["token_ratio"])


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=TokenUpdate, dataset=BoundedMixture, tags=MEASUREMENTS)
