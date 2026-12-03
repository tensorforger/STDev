"""
Rolling shard cache of encoded training samples: one directory per sample kind with vaezip shards written atomically by
producers (names sort by creation time), read at random by trainers, oldest shards evicted above a size limit.
Pipelines define their own shard schema (which tensors, which codecs) on top of these helpers.
"""

import os
import random
import time
from pathlib import Path
from typing import Callable, Iterator

import torch
import vaezip
from torch.utils.data import IterableDataset, get_worker_info
from vaezip.codecs.shortcuts import SHORTCUT_CONFIGS

SHARD_SUFFIX = ".vz.safetensors"
LATENT_CODEC = {**SHORTCUT_CONFIGS["lbrq_8bit"], "block_size": [1, 8, 8]}
SCALAR_CODEC = "cast_fp16"
EMPTY_CACHE_SLEEP_SECONDS = 5.0


def write_shard(directory: Path, writer_name: str, tensors: dict[str, torch.Tensor], codecs: dict[str, object]) -> Path:
    """
    Encodes every tensor with its codec and writes the shard through a hidden temporary file.

    args:
        tensors: name -> [N, ...] tensor; latents must be 5D [N, C, T, H, W] for LATENT_CODEC
        codecs: name -> vaezip codec config or shortcut name
    """
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{time.time_ns()}_{writer_name}"
    temporary_path = directory / f".{stem}.tmp"
    vaezip.save(
        {name: vaezip.encode(tensor.float().cpu(), codec=codecs[name]) for name, tensor in tensors.items()},
        path=temporary_path,
    )
    shard_path = directory / f"{stem}{SHARD_SUFFIX}"
    temporary_path.replace(shard_path)
    return shard_path


def read_shard_tensors(path: Path, names: tuple[str, ...]) -> dict[str, torch.Tensor]:
    """
    returns:
        name -> decoded tensor, dtype: torch.float32
    """
    encoded = vaezip.load(path)
    return {name: encoded[name].decode(dtype=torch.float32) for name in names}


def list_shards(directory: Path) -> list[Path]:
    """
    returns:
        shard paths, oldest first
    """
    if not directory.exists():
        return []
    return sorted(directory.glob(f"*{SHARD_SUFFIX}"))


def cache_size_bytes(cache_directory: Path) -> int:
    total = 0
    for root, _, file_names in os.walk(cache_directory):
        for file_name in file_names:
            try:
                total += os.stat(os.path.join(root, file_name)).st_size
            except FileNotFoundError:
                continue
    return total


def evict_oldest_shards(cache_directory: Path, size_limit_bytes: int) -> int:
    """
    Deletes the oldest shards over all sample kinds until the cache fits the limit.

    returns:
        number of deleted shards
    """
    total = cache_size_bytes(cache_directory)
    if total <= size_limit_bytes:
        return 0
    shards = sorted(cache_directory.glob(f"*/*{SHARD_SUFFIX}"), key=lambda path: path.name)
    deleted = 0
    for shard_path in shards:
        if total <= size_limit_bytes:
            break
        try:
            total -= shard_path.stat().st_size
            shard_path.unlink()
            deleted += 1
        except FileNotFoundError:
            continue
    return deleted


class ShardStreamDataset(IterableDataset):
    """
    Endless stream of samples from one shard directory: each worker loads a random shard of the current cache content
    and yields its samples in random order. Waits while the directory is empty.
    """

    def __init__(self, directory: Path, seed: str, read_samples: Callable[[Path], dict[str, torch.Tensor]]) -> None:
        """
        args:
            read_samples: shard path -> name -> [N, ...] tensors (all with the same N)
        """
        self.directory = directory
        self.seed = seed
        self.read_samples = read_samples

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        generator = random.Random(f"{self.seed}-{worker_id}-{time.time_ns()}")
        while True:
            shard_paths = list_shards(self.directory)
            if not shard_paths:
                time.sleep(EMPTY_CACHE_SLEEP_SECONDS)
                continue
            try:
                samples = self.read_samples(generator.choice(shard_paths))
            except (FileNotFoundError, OSError, KeyError, RuntimeError):
                continue
            sample_count = next(iter(samples.values())).shape[0]
            order = list(range(sample_count))
            generator.shuffle(order)
            for index in order:
                yield {name: tensor[index] for name, tensor in samples.items()}
