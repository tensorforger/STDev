"""Lossless BF16 AyVAE pairs with deduplicated opaque codes and one common calibration."""

import json
import random
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from stdev.pipelines.ayvae.scaling import DATA

SOURCES = ("4klsdb", "prism", "relaion", "danbooru")


class Row(NamedTuple):
    name: str
    digest: str
    height: int
    width: int
    variant: str
    hff: float

    @property
    def tokens(self) -> int:
        return self.height * self.width // 64


def records() -> dict[str, list[Row]]:
    seen = set()
    groups = {name: [] for name in SOURCES}
    for path in sorted(DATA.glob("records_*.jsonl")):
        for line in path.read_text().splitlines():
            row = Row(*json.loads(line))
            if row.digest in seen:
                continue
            seen.add(row.digest)
            groups[row.name].append(row)
    return groups


def write_rows(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def read_rows(path: Path) -> list[Row]:
    return [Row(*json.loads(line)) for line in path.read_text().splitlines()]


@lru_cache(maxsize=1000)
def opaque(height: int, width: int) -> torch.Tensor:
    """Opaque BF16 code [1,16,height/8,width/8] for a given pixel shape."""
    return load_file(DATA / "opaque" / f"{height}_{width}.safetensors")["alpha"]


def read(row: Row) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return BF16 raw [1,48,h,w] low and [1,48,2h,2w] high means, plus FP32 [1] HFF."""
    item = load_file(DATA / row.name / (row.digest + ".safetensors"))
    low, high = item["source"], item["target"]
    if high.size(1) == 32:
        low = torch.cat([low, opaque(row.height // 2, row.width // 2)], 1)
        high = torch.cat([high, opaque(row.height, row.width)], 1)
    return low, high, item["hff"]


def calibrate(rows: list[Row], path: Path) -> None:
    """Fit AR11 target and residual scales over all training calibration tokens."""
    path.parent.mkdir(exist_ok=True, parents=True)
    totals = torch.zeros(2, 48, device="cuda", dtype=torch.float64)
    squares = torch.zeros_like(totals)
    count = 0
    for row in rows:
        low, high, _ = read(row)
        target = high.cuda().float()
        residual = target - functional.interpolate(
            low.cuda().float(), scale_factor=2, mode="bilinear", align_corners=False
        )
        values = torch.cat([target, residual], 0)
        totals += values.sum((2, 3), dtype=torch.float64)
        squares += values.square().sum((2, 3), dtype=torch.float64)
        count += row.tokens
    center = totals / count
    scale = (squares / count - center.square()).sqrt()
    assert torch.isfinite(scale).all() and scale.min() > 0
    print(
        "calibration", count, scale.min(1).values.tolist(), scale.max(1).values.tolist(), flush=True
    )
    save_file(
        {
            name: value.float().cpu().view(1, 48, 1, 1)
            for name, value in zip(
                ("center", "offset", "scale", "residual"), (*center, *scale), strict=True
            )
        },
        path,
    )


def standardized(
    pair: tuple[torch.Tensor, torch.Tensor, torch.Tensor], stats: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Raw [1,48,h,w] low, [1,48,2h,2w] high, [1] HFF and [1,48,1,1] stats to normalized CUDA source, residual and HFF."""
    low, high, hff = pair
    low = low.cuda(non_blocking=True).float()
    high = high.cuda(non_blocking=True).float()
    residual = high - functional.interpolate(
        low, scale_factor=2, mode="bilinear", align_corners=False
    )
    return (
        (low - stats["center"]) / stats["scale"],
        residual / stats["residual"],
        hff.cuda(non_blocking=True),
    )


def shuffled(rows: list[Row], epoch: int) -> list[Row]:
    result = rows.copy()
    random.Random(579 + epoch).shuffle(result)
    return result
