"""Distributed AR10 fine-tuning on true opacity planes and opaque controls."""

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from stdev.pipelines.vae.alpha import AlphaCodec, to_gray
from stdev.pipelines.vae.batches import read_array
from stdev.pipelines.vae.engine import Batch, Stage, rank, stream
from stdev.pipelines.vae.layers import (
    KINDS,
    PROPORTIONS,
    TRAIN,
    TRAIN_MANIFEST,
    TRAIN_PIXELS,
    calibrated_basis,
    groups,
)
from stdev.pipelines.vae.selection import selection

BUCKETS = ((4, 256, 256), (4, 192, 256), (4, 256, 192), (6, 192, 192))
FREQUENCIES = (70, 10, 10, 10)


class AlphaBatches(Dataset):
    """Match AR10 category weights while taking only the alpha plane from each layer."""

    def __init__(self, process: int) -> None:
        self.process = process
        self.groups = groups()

    def __getitem__(self, step: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        """Bucket, [B,H,W,1] uint8 opacity in [0,255] and [7] sample counts."""
        bucket = random.Random(step + 74115).choices(range(len(BUCKETS)), FREQUENCIES)[0]
        batch, height, width = BUCKETS[bucket]
        source = read_array(TRAIN / "rgba.npy")
        generator = random.Random((step << 16) + self.process + 7402)
        values = np.full((batch, height, width, 1), 255, dtype=np.uint8)
        draws = generator.choices(range(len(self.groups)), PROPORTIONS, k=batch // 2)
        counts = torch.zeros(1 + len(self.groups), dtype=torch.long)
        counts[0] = batch // 2
        for index, group in enumerate(draws, start=batch // 2):
            row = generator.choice(self.groups[group])
            view = generator.randrange(4)
            top = generator.randrange(257 - height)
            left = generator.randrange(257 - width)
            values[index, :, :, 0] = source[row, view, top : top + height, left : left + width, 3]
            counts[group + 1] += 1
        return bucket, torch.from_numpy(values), counts


def alpha_loss(network: nn.Module, inputs: Batch) -> torch.Tensor:
    """[B,H,W,1] byte alpha to total, signed gray L1, normalized KL and raw code RMS."""
    opacity = inputs[0].permute(0, 3, 1, 2).float().div(127.5).sub(1)
    result, mean, log_variance = network(opacity)
    channel_kl = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).mean((0, 2, 3))
    kl = channel_kl.sum() / 32
    pixel = (result - to_gray(opacity)).abs().mean()
    total = pixel + 1e-4 * kl
    return torch.stack((total, pixel, kl, mean.square().mean().sqrt()))


def alpha_stage(rgb_run: str, step: int, tiny: bool) -> Stage:
    loader = stream(AlphaBatches(rank()), step)
    if tiny:
        model = AlphaCodec(tiny=True)
        parent_hash, basis_hash = None, None
    else:
        parent = selection(rgb_run)
        basis, basis_hash = calibrated_basis(parent)
        model = AlphaCodec(parent, basis)
        parent_hash = parent["sha256"]
    examples = [
        (torch.randint(256, (batch, height, width, 1), device="cuda", dtype=torch.uint8),)
        for batch, height, width in BUCKETS
    ]
    return Stage(
        model,
        alpha_loss,
        examples,
        loader,
        ("loss", "gray_l1", "kl", "rms", "norm"),
        ("opaque", *KINDS),
        5e-6,
        160,
        dict(
            stage="alpha",
            tiny=tiny,
            buckets=BUCKETS,
            rgb_run=rgb_run,
            rgb_sha256=parent_hash,
            basis_sha256=basis_hash,
            train_manifest=TRAIN_MANIFEST,
            train_rgba=TRAIN_PIXELS,
        ),
        score_key="composite_patch_fid",
    )
