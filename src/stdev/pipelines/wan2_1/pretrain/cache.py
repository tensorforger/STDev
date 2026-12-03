"""
Shard schema of the Wan 2.1 pretraining cache (one directory per pair type, see `stdev.data.shard_cache`).
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from stdev.data.shard_cache import (
    LATENT_CODEC,
    SCALAR_CODEC,
    SHARD_SUFFIX,
    ShardStreamDataset,
    cache_size_bytes,
    evict_oldest_shards,
    list_shards,
    read_shard_tensors,
)
from stdev.data.shard_cache import write_shard as write_tensor_shard

SHARD_KEYS = ("latents_source", "latents_target", "hff")
HFF_CODEC = SCALAR_CODEC

__all__ = [
    "EncodedShard",
    "write_shard",
    "read_shard",
    "list_shards",
    "cache_size_bytes",
    "evict_oldest_shards",
    "PairTypeDataset",
    "LATENT_CODEC",
    "SHARD_SUFFIX",
]


@dataclass
class EncodedShard:
    """
    latents_source: [N, 16, T_lr, h_lr, w_lr], latents_target: [N, 16, T_hr, h_hr, w_hr] (normalized Wan 2.1
    latents), hff: [N], values: [0...1], Immerkaer feature of the target pixels.
    """

    latents_source: torch.Tensor
    latents_target: torch.Tensor
    hff: torch.Tensor


def write_shard(directory: Path, writer_name: str, shard: EncodedShard) -> Path:
    codecs = {"latents_source": LATENT_CODEC, "latents_target": LATENT_CODEC, "hff": HFF_CODEC}
    return write_tensor_shard(directory, writer_name, asdict(shard), codecs)


def read_shard(path: Path) -> EncodedShard:
    return EncodedShard(**read_shard_tensors(path, SHARD_KEYS))


def read_samples(path: Path) -> dict[str, torch.Tensor]:
    return asdict(read_shard(path))


def PairTypeDataset(directory: Path, seed: str) -> ShardStreamDataset:
    """
    Endless sample stream of one pair type: latents_source [16, T_lr, h_lr, w_lr], latents_target
    [16, T_hr, h_hr, w_hr], hff [].
    """
    return ShardStreamDataset(directory, seed, read_samples)
