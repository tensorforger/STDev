"""
Shard schema of the FLUX.2 pretraining cache (one directory per pair type, see `stdev.data.shard_cache`). The H3
translator pipeline uses the same schema.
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

SHARD_KEYS = ("latents_source", "latents_target", "hff", "dataset_index", "variant_index")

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
    latents_source: [N, 32, h, w], latents_target: [N, 32, 2h, 2w] (normalized FLUX.2 latents),
    hff: [N], values: [0...1], Immerkaer feature of the target pixels,
    dataset_index: [N], index into DATASETS, variant_index: [N], index into SOURCE_VARIANTS.
    """

    latents_source: torch.Tensor
    latents_target: torch.Tensor
    hff: torch.Tensor
    dataset_index: torch.Tensor
    variant_index: torch.Tensor


def write_shard(directory: Path, writer_name: str, shard: EncodedShard) -> Path:
    tensors = {
        "latents_source": shard.latents_source[:, :, None],
        "latents_target": shard.latents_target[:, :, None],
        "hff": shard.hff,
        "dataset_index": shard.dataset_index,
        "variant_index": shard.variant_index,
    }
    codecs = {name: LATENT_CODEC if name.startswith("latents") else SCALAR_CODEC for name in tensors}
    return write_tensor_shard(directory, writer_name, tensors, codecs)


def read_shard(path: Path) -> EncodedShard:
    values = read_shard_tensors(path, SHARD_KEYS)
    return EncodedShard(
        values["latents_source"][:, :, 0],
        values["latents_target"][:, :, 0],
        values["hff"],
        values["dataset_index"].round().long(),
        values["variant_index"].round().long(),
    )


def read_samples(path: Path) -> dict[str, torch.Tensor]:
    return asdict(read_shard(path))


def PairTypeDataset(directory: Path, seed: str) -> ShardStreamDataset:
    """
    Endless sample stream of one pair type: latents_source [32, h, w], latents_target [32, 2h, 2w], hff [],
    dataset_index [], variant_index [].
    """
    return ShardStreamDataset(directory, seed, read_samples)
