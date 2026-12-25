"""Match RGB errors over the whole 16-pixel synthesis grid, including both Ay subgrids."""

import torch
from consistency_v12 import Consistent, Simulations
from interface import Plan
from privileged_v9 import Aligned
from robust_v10 import AyStress
from training_v1 import run


class Regularized(AyStress):
    """Measure the 2× output phases of each 8-pixel Ay input patch."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        self.objective.period = self.options.get("period", 16)


class Translator(Consistent):
    """Measure phases across the full patch of a stride-16 native encoder."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        self.objective.period = self.options.get("period", 16)


def train(plan: Plan, smoke: bool) -> None:
    implementation, data = {
        "through": (Translator, Simulations),
        "upscaler": (Regularized, Aligned),
    }[plan.task]
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, implementation, data)
