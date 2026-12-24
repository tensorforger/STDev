"""Use a matched real-versus-generated comparison to train the DINOv2 token critic."""

from typing import TYPE_CHECKING

import torch
from cropmix_v1 import FixedCrops
from distribution_v1 import MEASUREMENTS, Distribution, DistributionUpdate, groups
from multitrain_v1 import train as multiscale_train
from paired_head_v1 import criterion
from token_v1 import maps, token_critic
from torch import Tensor, nn

if TYPE_CHECKING:
    from interface import Plan


def ranking_loss(
    critic: nn.Module, predicted: Tensor, reference: Tensor, ratio: float
) -> tuple[Tensor, Tensor]:
    """Matched [B,C,h,w] spatial features to the generator score and paired discriminator penalty."""
    critic.requires_grad_(False)
    score = -critic(predicted).float().mean()
    critic.requires_grad_(True)
    joined = torch.cat((reference.detach(), predicted.detach()))
    real, fake = critic(joined).float().chunk(2)
    return score, criterion(real, fake, ratio)


class RankedTokens(nn.Module):
    """Keep the paired images, predictor gradients, and original independent VGG critics."""

    def __init__(
        self, previous: Distribution, extra: nn.Module, ratio: float, ranking: float
    ) -> None:
        super().__init__()
        if previous.kind != "dino" or not 0 <= ranking <= 1 or not 0 < ratio <= 2:
            raise ValueError((previous.kind, ratio, ranking))
        self.previous = previous
        self.extra = extra
        self.ratio = ratio
        self.ranking = ranking

    def forward(
        self, result: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Signed shifted [B,3,H,W] pairs to perceptual, generator, critic, moment and cosine losses."""
        previous = self.previous
        feature, generator, hinge, distance, _ = previous.base(result, image)
        first, second = previous.semantic.patches(result), previous.semantic.patches(image)
        cosine = torch.stack(
            [1 - (x * y).sum(-1).mean() for x, y in zip(first, second, strict=True)]
        ).mean()
        if previous.band:
            x = torch.cat([groups(item, previous.width) for item in first], 0)
            y = torch.cat([groups(item, previous.width) for item in second], 0)
            distance = (previous.moments(x, y) + 1e-5).sqrt()
        extra, penalty = ranking_loss(self.extra, maps(first), maps(second), self.ranking)
        return feature, generator + self.ratio * extra, hinge + penalty, distance, cosine


class RankingUpdate(DistributionUpdate):
    """Keep the token critic optimizer unchanged when removing moments or changing its loss."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        if self.critic is None or plan.options.get("critic") != "features":
            raise ValueError("Keep the VGG feature critics")
        extra = token_critic().to(device="cuda", memory_format=torch.channels_last)
        self.challenger.add_param_group({"params": extra.parameters()})
        self.modules.append(extra)
        self.critic = nn.ModuleList((self.critic, extra))
        self.objective.original = RankedTokens(
            self.distribution, extra, plan.options["token_ratio"], plan.options["ranking"]
        )


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=RankingUpdate, dataset=FixedCrops, tags=MEASUREMENTS)
