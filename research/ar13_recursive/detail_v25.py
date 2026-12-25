"""Train selected crops at native photographic detail without changing the source or depth mix."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
import torch
from chroma_v24 import Registered
from data_v1 import Mixture, Pool, read
from deep_v21 import depth_pools
from feedback_v23 import CoupledStage
from inputs import ANCHORS, TRAIN, filename
from interface import Plan
from photos_v5 import Photos
from privileged_v9 import Matched
from training_v1 import run


class Detail(Pool):
    """Use the registered 2048² target for these original 1024² observations."""

    def target(self, row: int) -> np.ndarray:
        """Return the indexed HWC 2048² frame in byte RGB."""
        return read(filename(TRAIN, "detail", 2048))[row]


def pools(plan: Plan) -> list[Pool]:
    """Move a fraction of full photo draws at each selected depth to genuine 2048² supervision."""
    rates = plan.options["detail_views"]
    if not rates or not set(rates).issubset({"single", "recursive", "third", "fourth"}):
        raise ValueError(rates)
    if not all(0 < v < 1 for v in rates.values()):
        raise ValueError(rates)
    original = depth_pools(plan)
    count = len(read(filename(TRAIN, "detail", 2048)))
    extras = defaultdict(float)
    output = []
    for item in original:
        shape = item.size
        share = rates.get(shape.mode, 0.0)
        if not share or not isinstance(item, Photos) or shape.side != 1024:
            output.append(item)
            continue
        source = item.source.removeprefix("photos_")
        if not source.startswith(("deep_", "base_")) and source != "ay":
            raise ValueError(item.source)
        name = source.split("_")[-1]
        if name not in ANCHORS or shape.alpha:
            raise ValueError(item)
        output.append(replace(item, weight=item.weight * (1.0 - share)))
        size = replace(shape, side=2048, batch=plan.options.get("detail_batch", shape.batch))
        extras[size, name] += item.weight * share
    if {s.mode for s, _ in extras} != set(rates):
        raise ValueError("Every requested depth must have a matching photo pool")
    for (size, source), weight in extras.items():
        prefix = "large_" if size.factor == 2 and source != "ay" else ""
        path = filename(TRAIN, prefix + source + "_detail", 2048 // size.factor)
        if read(path).shape != (count, 48, 256 // size.factor, 256 // size.factor):
            raise ValueError(path)
        output.append(Detail("detail_" + source, size, weight, "detail", path))
    for mode in plan.options["modes"]:

        def total(items: list[Pool]) -> float:
            return sum(p.weight for p in items if p.size.mode == mode)

        if abs(total(original) - total(output)) > 1e-8:
            raise ValueError(mode)
    return output


class Inputs(Mixture):
    """Match each clean Ay teacher to the same image and crop at both resolutions."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan, pools(plan))
        transfer = plan.options.get("transfer", {})
        for index, stage in enumerate(self.stages):
            if stage.size.mode == "replay" or stage.size.alpha:
                continue
            seed = plan.seed + index
            aligned = Matched(stage, seed)
            if transfer.get(stage.size.mode) and stage.size.side != 2048:
                self.stages[index] = CoupledStage(aligned, seed)
            else:
                self.stages[index] = aligned


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Registered, Inputs)
