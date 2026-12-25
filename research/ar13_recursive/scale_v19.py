"""Separate feature distributions for the first and second enlargement during student training."""

from copy import deepcopy

import torch
from data_v1 import Batch
from extended_v18 import LongUpscaler
from interface import Plan
from privileged_v9 import Aligned
from torch import Tensor
from training_v1 import run


class PerScale(LongUpscaler):
    """Keep the critic and encoder shared. Use dedicated DINO moments on the recursive path."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if plan.task != "upscaler" or not self.options["modes"].get("recursive"):
            raise ValueError("This comparison needs a recursive student")
        self.recursive = deepcopy(self.distribution.moments)

    def schedule(self, step: int, steps: int) -> float:
        self.recursive.active.fill_(1)
        return super().schedule(step, steps)

    def objective_terms(self, batch: Batch) -> tuple[Tensor, ...]:
        """Return scalar supervision and fidelity statistics for one fixed-scale crop batch."""
        if batch.size.mode != "recursive":
            return super().objective_terms(batch)
        standard = self.distribution.moments
        self.distribution.moments = self.recursive
        try:
            return super().objective_terms(batch)
        finally:
            self.distribution.moments = standard


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, PerScale, Aligned)
