"""Study the standalone translator loss separately from the signal coming through the upscaler."""

from copy import deepcopy

import torch
from consistency_v12 import Simulations
from data_v1 import Batch
from interface import Plan
from objectives_v4 import LocalEnergy
from phase_v14 import Translator
from torch import Tensor
from training_v1 import run


class Standalone(Translator):
    """Keep a separate set of feature statistics or adjust reconstruction terms just at 1×."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        self.moments = self.distribution.moments
        if self.options.get("separate_moments"):
            self.moments = deepcopy(self.moments)
        self.features = self.objective.original
        if energy := self.options.get("standalone_energy"):
            self.features = LocalEnergy(self.features, energy / self.options["perceptual"])
        self.gain = self.options.get("standalone_adversarial", 1.0)

    def schedule(self, step: int, steps: int) -> float:
        self.moments.active.fill_(1)
        return super().schedule(step, steps)

    def objective_terms(self, batch: Batch) -> tuple[Tensor, ...]:
        """Scalar loss terms for the captured 1× or enlargement branch, and a PSNR diagnostic."""
        if batch.size.mode != "translate":
            return super().objective_terms(batch)
        shared_moments = self.distribution.moments
        shared_features = self.objective.original
        self.distribution.moments = self.moments
        self.objective.original = self.features
        try:
            pixel, feature, generator, *others = super().objective_terms(batch)
        finally:
            self.distribution.moments = shared_moments
            self.objective.original = shared_features
        return pixel, feature, generator * self.gain, *others


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Standalone, Simulations)
