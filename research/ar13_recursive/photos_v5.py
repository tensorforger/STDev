"""Blend 19,957 screened base photos with the fixed AR13 multiscale, multidomain pool."""

import json
from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import numpy as np
import torch
from data_v1 import Mixture, Pool, groups, read
from inputs import TRAIN, filename
from interface import Plan
from objectives_v4 import ChainObjective, TranslatorObjective, UpscalerObjective
from photos import RGB, TAIGA
from recursion_v2 import Boundary
from training_v1 import run

PHOTOS = TRAIN / "photos"


@lru_cache(maxsize=1)
def positions() -> list[list[int]]:
    """Map the ordered lower-resolution means to eligible rows of the original AR12 shards."""
    rows = json.loads((TAIGA / "index.json").read_text())
    if len(rows) != 19957:
        raise ValueError("Incomplete AR12 photo set")
    return rows


@dataclass(frozen=True)
class Photos(Pool):
    """Use exact 1024² targets or the corresponding 512² boundary for a projective loss."""

    def target(self, row: int) -> np.ndarray:
        """Byte RGB HWC. Full frames are read from their original AR12 shards without duplication."""
        if self.size.side == 512 or self.size.mode == "project":
            low = read(filename(PHOTOS, "rgb", 512))[row]
            if self.size.side == 512:
                return low
            return cv2.resize(low, (1024, 1024), interpolation=cv2.INTER_NEAREST)
        shard, local = positions()[row]
        return read(RGB / f"{shard:03d}.npy")[local]


def include_photos(pool: Pool, settings: dict) -> list[Pool]:
    """A per-mode probability changes only the group being augmented."""
    config = pool.size
    if config.mode == "project":
        if config.alpha:
            raise ValueError(config)
        pool = Boundary(pool.source, config, pool.weight, pool.pixels, pool.codes, pool.limit)
    if config.alpha:
        return [pool]
    ratio = settings.get("photo_ratio", 0.0)
    if config.mode == "translate":
        ratio = settings.get(f"translation_photos_{config.side}", 0.0)
    elif config.side != 1024:
        ratio = 0.0
    if not 0 < ratio <= 1:
        return [pool]
    target = config.side // config.factor
    choices = settings.get("photo_sources", {pool.source: 1.0})
    if config.mode == "translate":
        choices = {pool.source: 1.0}
    alternatives = []
    for origin, weight in choices.items():
        path = filename(PHOTOS, origin, target)
        if len(read(path)) > len(positions()):
            raise ValueError(path)
        alternatives.append(
            Photos(
                "photos_" + origin,
                config,
                pool.weight * ratio * weight / sum(choices.values()),
                pool.pixels,
                path,
            )
        )
    if ratio < 1:
        alternatives.insert(0, replace(pool, weight=pool.weight * (1 - ratio)))
    return alternatives


class PhotoInputs(Mixture):
    """Provide a shared photo pool only on specified objectives and scales."""

    def __init__(self, plan: Plan) -> None:
        entries = []
        default = {"translate": 1.0} if plan.task == "translator" else {"single": 1.0}
        for mode, proportion in plan.options.get("modes", default).items():
            if not proportion:
                continue
            options = {
                **plan.options,
                **plan.options.get(mode + "_options", {}),
                "modes": {mode: proportion},
            }
            for item in groups(replace(plan, options=options)):
                entries.extend(include_photos(item, options))
        super().__init__(plan, entries)


def train(plan: Plan, smoke: bool) -> None:
    implementation = {
        "translator": TranslatorObjective,
        "upscaler": UpscalerObjective,
        "joint": ChainObjective,
        "through": ChainObjective,
    }[plan.task]
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, implementation, PhotoInputs)
