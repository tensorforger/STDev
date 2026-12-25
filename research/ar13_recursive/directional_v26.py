"""Reduce the part of input error that survives a final upscaling pass."""

import torch
from chroma_v24 import Registered
from data_v1 import Batch
from detail_v25 import Inputs
from interface import Plan
from torch import Tensor
from torch.nn import functional
from training_v1 import run


def carried_error(
    previous: Tensor, final: Tensor, target: Tensor, retention: float, floor: float = 1.0
) -> Tensor:
    """Penalize positive error projection above a tolerance in aligned RGB frequency bands.

    previous: [B,3,H/2,W/2] signed RGB before the last pass, H and W multiples of 32.
    final, target: [B,3,H,W] signed prediction and reference.
    retention: permitted fraction of the input error in each direction.
    floor: byte-level stabilization for nearly perfect conditions.
    Returns a scalar loss in signed RGB units. Only the final prediction receives gradients.
    """
    if previous.shape != (*final.shape[:2], final.shape[2] // 2, final.shape[3] // 2):
        raise ValueError((previous.shape, final.shape))
    if final.shape != target.shape or any(size % 32 for size in target.shape[-2:]):
        raise ValueError((final.shape, target.shape))
    if not 0 <= retention <= 1 or floor <= 0:
        raise ValueError((retention, floor))
    reference = functional.avg_pool2d(target.detach().float(), 2)
    before = previous.detach().float() - reference
    after = functional.avg_pool2d(final.float(), 2) - reference

    def penalty(x: Tensor, y: Tensor, side: int) -> Tensor:
        """Return the masked projection of [B,3,h,w] errors on matching square neighborhoods."""
        power = functional.avg_pool2d(x.square(), side).mean(1)
        dot = functional.avg_pool2d(x * y, side).mean(1)
        excess = functional.relu(dot - retention * power)
        return (excess * torch.rsqrt(power + (floor / 127.5) ** 2)).mean()

    costs = []
    for side in (16, 8, 4):
        a = functional.avg_pool2d(before, 2)
        b = functional.avg_pool2d(after, 2)
        x = before - functional.interpolate(a, scale_factor=2, mode="nearest")
        y = after - functional.interpolate(b, scale_factor=2, mode="nearest")
        costs.append(penalty(x, y, side))
        before, after = a, b
    costs.append(penalty(before, after, 2))
    return sum(costs) / len(costs)


class Directional(Registered):
    """Supervise retention only where a real translated or prior prediction error is observable."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if not self.penalty or not self.options.get("carry_weight"):
            raise ValueError("This ablation extends the drift term on the same decoded input crop")

    def paired(self, batch: Batch, raw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Raw [B,48,h,w] to aligned signed RGB [B,3,8h,8w], truth and scalar auxiliary loss."""
        previous = self.input_view
        prediction, truth, cost = super().paired(batch, raw)
        if previous is not None:
            scale = self.options["carry_weight"]
            if isinstance(scale, dict):
                scale = scale.get(batch.size.mode, 0.0)
            if scale:
                cost = cost + scale * carried_error(
                    previous, prediction, truth, self.options.get("carry_limit", 0.7)
                )
        return prediction, truth, cost


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Directional, Inputs)
