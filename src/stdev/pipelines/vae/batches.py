"""Per-update multiresolution batches from independent online crop caches."""

import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from stdev.training.run_paths import data_run_paths

BUCKETS = (
    (4, 256, 256),
    (4, 192, 320),
    (4, 320, 192),
    (2, 320, 384),
    (2, 384, 320),
    (2, 256, 512),
    (2, 512, 256),
    (1, 512, 512),
)
FREQUENCIES = (40, 10, 10, 10, 10, 6, 6, 8)
RGB_SOURCES = ("4klsdb", "relaion", "danbooru")
MIX = (0.50, 0.30, 0.20)


@lru_cache(maxsize=128)
def read_array(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r", allow_pickle=False)


class ColorBatches(Dataset):
    """The step controls bucket choice across ranks. Image draws are rank-specific."""

    def __init__(self, data_run: str, rank: int) -> None:
        self.directory = data_run_paths(data_run).cache
        self.rank = rank
        self.calls = 0
        self.paths: dict[str, list[Path]] = {}

    def refresh(self) -> None:
        for name in RGB_SOURCES:
            self.paths[name] = sorted((self.directory / name).glob("*.npy"))
            if not self.paths[name]:
                raise RuntimeError(f"No data shards for {name} in {self.directory}")

    def __getitem__(self, step: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        """Bucket index, [B,H,W,3] uint8 RGB crops, and [3] per-source counts."""
        if self.calls % 64 == 0:
            self.refresh()
        self.calls += 1
        bucket = random.Random(step + 74813).choices(range(len(BUCKETS)), FREQUENCIES)[0]
        batch, height, width = BUCKETS[bucket]
        generator = random.Random((step << 16) + self.rank + 510)
        draws = generator.choices(RGB_SOURCES, MIX, k=batch)
        output = np.empty((batch, height, width, 3), dtype=np.uint8)
        for index, name in enumerate(draws):
            try:
                shard = read_array(generator.choice(self.paths[name]))
            except FileNotFoundError:
                self.refresh()
                shard = read_array(generator.choice(self.paths[name]))
            row = generator.randrange(len(shard))
            top = generator.randrange(shard.shape[1] - height + 1)
            left = generator.randrange(shard.shape[2] - width + 1)
            output[index] = shard[row, top : top + height, left : left + width]
        return (
            bucket,
            torch.from_numpy(output),
            torch.tensor([draws.count(name) for name in RGB_SOURCES]),
        )
