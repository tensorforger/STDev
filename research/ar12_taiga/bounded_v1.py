"""Keep the native context while limiting local training area for large readouts."""

from collections import defaultdict
from dataclasses import replace
from math import sqrt
from typing import TYPE_CHECKING

import numpy as np
from jitter_v1 import JitterUpdate
from multiscale_v1 import DEFAULT_MIX, Geometry, Group, Mixture, Stage, groups, weights
from multitrain_v1 import train as multiscale_train

if TYPE_CHECKING:
    from interface import Plan


def bounded(size: Geometry, limit: int, alignment: int) -> Geometry:
    """Inscribed, roughly aspect-preserving supervised crop with a hard pixel budget."""
    if limit < alignment**2 or alignment < 16 or alignment % 16:
        raise ValueError((limit, alignment))
    scale = min(1.0, sqrt(limit / (size.crop_height * size.crop_width)))
    height = max(alignment, int(size.crop_height * scale) // alignment * alignment)
    width = max(alignment, int(size.crop_width * scale) // alignment * alignment)
    batch = min(size.batch, limit // (height * width))
    if batch < 1 or height > size.crop_height or width > size.crop_width:
        raise ValueError((size, height, width, limit))
    return replace(size, crop_height=height, crop_width=width, batch=batch)


class BoundedMixture(Mixture):
    """Weight by original sample count after merging all geometrically compatible shards."""

    stage_type: type[Stage] = Stage

    def __init__(self, plan: "Plan") -> None:
        limit = plan.options.get("maximum_pixels", 768**2)
        alignment = plan.options.get("crop_alignment", 64)
        areas: dict[Geometry, list[Group]] = defaultdict(list)
        for size, shards in groups(plan).items():
            areas[bounded(size, limit, alignment)].extend(shards)
        probabilities = weights(areas, plan.options.get("mix", DEFAULT_MIX))
        self.sizes = list(areas)
        self.thresholds = np.cumsum([sum(probabilities[size]) for size in self.sizes])
        self.thresholds[-1] = 1
        self.rng = np.random.default_rng(plan.seed + 100)
        self.stages = [
            self.stage_type(plan, size, areas[size], probabilities[size], plan.seed + i)
            for i, size in enumerate(self.sizes)
        ]
        self.steps = np.zeros(len(self.sizes), dtype=np.int64)


def train(plan: "Plan", smoke: bool) -> None:
    """Train from the complete native means at every scale. Specify jitter explicitly."""
    if "jitter" not in plan.options:
        raise ValueError("Select the span for shared feature shifts, or zero to disable")
    multiscale_train(plan, smoke, operation=JitterUpdate, dataset=BoundedMixture)
