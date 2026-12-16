"""Deterministic rank-balanced passes over atomic windows of complete, variable-size pairs."""

import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import load_file

from stdev.pipelines.ayvae.cache import Row, read, read_rows
from stdev.pipelines.ayvae.pretrain.config import REUSE, WINDOW, window_directory
from stdev.training.run_paths import RunPaths


def order(rows: list[Row], number: int, world: int) -> list[Row]:
    """Shuffle within small area ranges, then shuffle the equal-work rank groups."""
    assert len(rows) == WINDOW and WINDOW % (world * 4) == 0
    generator = random.Random(721050 + number)
    ordered = sorted(rows, key=lambda record: record.tokens)
    groups = []
    for start in range(0, len(ordered), 4 * world):
        section = ordered[start : start + 4 * world]
        generator.shuffle(section)
        groups.extend(section[i : i + world] for i in range(0, len(section), world))
    generator.shuffle(groups)
    return [row for group in groups for row in group]


def load_pair(
    directory: Path, row: Row, seed: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Raw BF16 [1,48,h,w] and [1,48,2h,2w] means plus HFF [1] in [0,1]."""
    if seed:
        return read(row)
    pair = load_file(directory / (row.digest + ".safetensors"))
    return pair["source"], pair["target"], pair["hff"]


class Stream:
    """Prefetch only committed windows. Cursor counts globally consumed images."""

    def __init__(self, data: RunPaths, cursor: int, rank: int, world: int) -> None:
        self.data = data
        self.rank = rank
        self.world = world
        self.cursor = cursor
        self.next_position = cursor
        self.pool = ThreadPoolExecutor(3)
        self.pending = deque()
        self.epoch = -1
        self.refill()

    def refill(self) -> None:
        while len(self.pending) < 16:
            epoch, offset = divmod(self.next_position, WINDOW)
            if self.epoch != epoch:
                directory = window_directory(self.data, epoch // REUSE)
                manifest = directory / "rows.jsonl"
                if not manifest.is_file():
                    return
                self.rows = order(read_rows(manifest), epoch, self.world)
                self.directory = directory
                self.seed = (directory / "seed").exists()
                self.epoch = epoch
            row = self.rows[offset + self.rank]
            self.pending.append((row, self.pool.submit(load_pair, self.directory, row, self.seed)))
            self.next_position += self.world

    def take(self, count: int) -> list:
        """Return count local rows with [1,48,h,w], [1,48,2h,2w] means and [1] HFF."""
        self.refill()
        if len(self.pending) < count:
            raise RuntimeError("No committed input window")
        result = []
        for _ in range(count):
            row, future = self.pending.popleft()
            result.append((row, future.result()))
        self.cursor += count * self.world
        self.refill()
        return result

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
