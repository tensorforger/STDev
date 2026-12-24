"""Control native-cell errors independently for each image before feature jitter."""

from typing import TYPE_CHECKING

from bounded_v1 import BoundedMixture
from distribution_v1 import MEASUREMENTS
from jitter_v1 import Jitter
from multitrain_v1 import train as multiscale_train
from token_v1 import TokenUpdate
from torch import Tensor, nn

if TYPE_CHECKING:
    from interface import Plan


def per_image_phase(prediction: Tensor, target: Tensor, period: int) -> Tensor:
    """Remove per-image channel means before measuring each phase's absolute signed RGB bias.

    Args:
        prediction: [B,3,H,W] reconstruction on the signed RGB scale, H and W divisible by period.
        target: matching [B,3,H,W] real RGB in [-1,1].
        period: native stride in pixels.
    Returns:
        Scalar mean over images, channels and phases.
    """
    residual = (prediction - target).unflatten(-2, (-1, period)).unflatten(-1, (-1, period))
    means = residual.mean((2, 4))
    return (means - means.mean((2, 3), keepdim=True)).abs().mean()


class PerImage(nn.Module):
    """Use the original perceptual and critic maps after measuring the unshifted per-image error."""

    def __init__(self, objective: Jitter) -> None:
        super().__init__()
        self.objective = objective
        self.period = objective.period
        self.penalty = objective.penalty
        self.band = objective.band
        self.quantile = objective.quantile
        objective.penalty = 0.0

    @property
    def active(self) -> Tensor:
        """Scalar device integer indicating whether the shared feature shift is active."""
        return self.objective.active

    def forward(
        self, result: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Matched signed [B,3,H,W] RGB to scalar feature, generator, hinge, moment and cosine losses."""
        penalty = per_image_phase(result, image, self.period)
        scores = self.objective(result, image)
        return scores[0] + self.penalty * penalty, *scores[1:]


class PhaseUpdate(TokenUpdate):
    """Retain the same DINOv2 and VGG adversarial objectives for all four controls."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        if plan.options.get("image_phase"):
            if not self.objective.penalty:
                raise ValueError("Choose a positive image phase weight")
            self.objective = PerImage(self.objective)


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=PhaseUpdate, dataset=BoundedMixture, tags=MEASUREMENTS)
