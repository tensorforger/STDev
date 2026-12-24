"""Hold supervised area and batch size fixed across sources with different native frame sizes."""

from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from distribution_v1 import MEASUREMENTS, DistributionUpdate
from multiscale_v1 import DEFAULT_MIX, Geometry, Group, Mixture, Stage, groups, weights
from multitrain_v1 import train as multiscale_train
from token_v1 import TokenUpdate

if TYPE_CHECKING:
    from interface import Plan


def buckets(plan: "Plan") -> tuple[dict[Geometry, list[Group]], dict[Geometry, list[float]]]:
    """Regroup screened indices by full frame size while fixing the local crop geometry."""
    if plan.crop % 256 or min(plan.crop, plan.batch) < 1:
        raise ValueError("Use positive batches and crops aligned to 256 pixels")
    if plan.crop**2 * plan.batch != plan.options["maximum_pixels"]:
        raise ValueError("The local batch must exhaust the stated pixel budget")
    areas = defaultdict(list)
    for size, shards in groups(plan).items():
        if min(size.height, size.width) < plan.crop:
            raise ValueError((size, plan.crop))
        key = replace(size, crop_height=plan.crop, crop_width=plan.crop, batch=plan.batch)
        areas[key].extend(shards)
    probabilities = weights(areas, plan.options.get("mix", DEFAULT_MIX))
    return dict(areas), probabilities


class FixedCrops(Mixture):
    """Sample aligned crops with the usual image mixture and whole-frame conditioning."""

    def __init__(self, plan: "Plan") -> None:
        areas, probabilities = buckets(plan)
        self.sizes = list(areas)
        self.thresholds = np.cumsum([sum(probabilities[size]) for size in self.sizes])
        self.thresholds[-1] = 1
        self.rng = np.random.default_rng(plan.seed + 100)
        self.stages = [
            Stage(plan, size, areas[size], probabilities[size], plan.seed + i)
            for i, size in enumerate(self.sizes)
        ]
        self.steps = np.zeros(len(self.sizes), dtype=np.int64)


def train(plan: "Plan", smoke: bool) -> None:
    operation = TokenUpdate if plan.options.get("token_ratio") else DistributionUpdate
    multiscale_train(plan, smoke, operation=operation, dataset=FixedCrops, tags=MEASUREMENTS)
