"""Keep local contrast calibrated to the truth when unobserved detail is synthesized."""

import torch
from chroma_v24 import Registered
from data_v1 import Batch
from detail_v25 import Inputs
from directional_v26 import Directional
from interface import Plan
from torch import Tensor
from torch.nn import functional
from training_v1 import run


def bands(image: Tensor, tile: int = 32) -> Tensor:
    """Return squared luma contrast in three octaves, aligned over the same tile.

    image: [B,3,H,W] RGB in any linear numeric range. H and W are multiples of tile.
    result: [B,3,H/tile,W/tile] per-tile mean square in input units at 1×, 1/2 and 1/4.
    """
    if tile % 4 or tile < 8 or image.ndim != 4 or image.shape[1] != 3:
        raise ValueError((image.shape, tile))
    if any(n % tile for n in image.shape[-2:]):
        raise ValueError(image.shape)
    r, g, b = image.float().split(1, dim=1)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    values = []
    for level in range(3):
        if level:
            luma = functional.avg_pool2d(luma, 2)
        border = functional.pad(luma, (1, 1, 1, 1), mode="reflect")
        detail = luma - functional.avg_pool2d(border, kernel_size=3, stride=1)
        values.append(functional.avg_pool2d(detail.square(), tile >> level))
    return torch.cat(values, dim=1)


def local_contrast(prediction: Tensor, target: Tensor, floor: float = 0.3) -> Tensor:
    """Compare local RMS in signed RGB units using a floor in byte levels.

    prediction, target: [B,3,H,W] signed RGB with H and W divisible by 32.
    result: scalar absolute contrast error averaged over images, octaves and locations.
    """
    if prediction.shape != target.shape or floor <= 0:
        raise ValueError((prediction.shape, target.shape, floor))
    variance = (floor / 127.5) ** 2
    observed = (bands(prediction) + variance).sqrt()
    expected = (bands(target.detach()) + variance).sqrt()
    return (observed - expected).abs().mean()


class Contrast(Registered):
    """Match registered detail amounts while retaining the normal RGB and perceptual losses."""

    def paired(self, batch: Batch, raw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Raw [B,48,h,w] Ay to signed [B,3,8h,8w] RGB, reference and scalar loss."""
        prediction, truth, cost = super().paired(batch, raw)
        scale = self.options["contrast"]
        if not batch.size.alpha and batch.size.mode != "replay":
            cost = cost + scale * local_contrast(prediction, truth)
        return prediction, truth, cost


class Both(Contrast, Directional):
    """Keep directional error feedback when that is part of the parent recipe."""


def train(plan: Plan, smoke: bool) -> None:
    trainer = Both if plan.options.get("carry_weight") else Contrast
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, trainer, Inputs)
