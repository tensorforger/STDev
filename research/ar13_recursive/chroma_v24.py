"""Keep coarse color and scene brightness registered when an upscaler feeds itself."""

import torch
from data_v1 import Batch
from feedback_v23 import Examples, Feedback
from interface import Plan
from torch import Tensor
from torch.nn import functional
from training_v1 import run


def color_error(image: Tensor, target: Tensor, radius: float) -> Tensor:
    """Return a scalar RGB bias loss over 64² tiles and the complete signed [B,3,H,W] crop.

    H and W must be divisible by 64. Radius is the transition to linear error in byte levels.
    Keep the batch dimension until the absolute deviation so opposing casts cannot cancel.
    """
    if image.shape != target.shape or image.shape[1] != 3 or radius <= 0:
        raise ValueError((image.shape, target.shape, radius))
    if any(x % 64 for x in image.shape[-2:]):
        raise ValueError(image.shape)
    grid = functional.avg_pool2d((image - target).float(), 64)
    total = grid.mean((-1, -2), keepdim=True)
    eps = radius / 127.5

    def robust(values: Tensor) -> Tensor:
        """Average smooth absolute displacement over per-image [B,3,h,w] signed differences."""
        return (values.square() + eps**2).sqrt().mean() - eps

    return 0.5 * (robust(total) + robust(grid))


class Registered(Feedback):
    """Penalize cumulative color error against the original target across supervised depths."""

    def paired(self, batch: Batch, raw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Raw [B,48,h,w] latent to aligned signed RGB [B,3,8h,8w] and scalar loss."""
        image, truth, extra = super().paired(batch, raw)
        if not batch.size.alpha and batch.size.mode != "replay":
            weight = self.options.get("color_weight", 0.0)
            if weight:
                extra = extra + weight * color_error(image, truth, self.options.get("radius", 0.75))
        return image, truth, extra


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Registered, Examples)
