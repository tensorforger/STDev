"""AR09 fixed data, model interface and local paths."""

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import IterableDataset, get_worker_info

from stdev.paths import (
    DEV_DIRECTORY,
    MODELS_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
    research_run_directory,
)

PHASE = Path(__file__).parent.name
DATA = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k"
torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))


class Crops(IterableDataset):
    """Uniform random RGB crops from memory-mapped 1024 px sources."""

    def __init__(self, size: int, seed: int, smoke: bool) -> None:
        super().__init__()
        self.size = size
        self.seed = seed
        self.shards = [np.load(path, mmap_mode="r") for path in sorted(DATA.glob("*.npy"))]
        self.ends = np.cumsum([len(shard) for shard in self.shards])
        if not smoke:
            assert self.ends[-1] == len(json.loads((DATA / "manifest.json").read_text())) <= 50000

    def __iter__(self) -> "Iterator[np.ndarray]":
        worker = get_worker_info()
        random = np.random.default_rng([self.seed, worker.id if worker else 0])
        while True:
            index = random.integers(self.ends[-1])
            shard = self.ends.searchsorted(index, side="right")
            row = index - (self.ends[shard - 1] if shard else 0)
            top, left = random.integers(1025 - self.size, size=2)
            yield self.shards[shard][row, top : top + self.size, left : left + self.size].copy()


class Autoencoder(nn.Module):
    """The posterior and decoder are local functions, including at the image boundary."""

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """RGB [B,3,H,W] in [0,1] to posterior means [B,32,1,H/8,W/8], float32 CUDA."""
        return self.posterior(pixels.mul(2).sub(1).to(torch.bfloat16))[0].float().unsqueeze(2)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Means [B,32,1,h,w] to unclamped RGB [B,3,8h,8w] on the [0,1] scale, float32 CUDA."""
        return self.reconstruct(latents.squeeze(2).to(torch.bfloat16)).float().add(1).mul(0.5)

    def single_forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Means [B,32,1,h,w] to one decoder output [B,3,8h,8w], CUDA."""
        return self.decode(latents)


class Experiment(ABC):
    def directory(self, smoke: bool = False) -> Path:
        if smoke:
            return DEV_DIRECTORY / PHASE / self.get_name()
        return research_run_directory(PHASE, self.get_name())

    @abstractmethod
    def get_name(self) -> str: ...

    @abstractmethod
    def train(self, smoke_mode: bool = False) -> None: ...

    @abstractmethod
    def build(self) -> Autoencoder: ...

    def load(self, smoke: bool) -> Autoencoder:
        model = self.build()
        state = torch.load(
            self.directory(smoke) / "checkpoints" / "model.pt",
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state)
        return model.to(
            device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
        ).eval()
