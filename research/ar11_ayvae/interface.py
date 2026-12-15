"""Fixed training data, residual coordinates and inference contract for AR11."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file
from torch import nn

from stdev.paths import DEV_DIRECTORY, TRAINING_DATA_DIRECTORY, research_run_directory

PHASE = Path(__file__).parent.name
DATA = TRAINING_DATA_DIRECTORY / "ayvae_4klsdb_20k"


def directory(name: str, smoke: bool = False) -> Path:
    return DEV_DIRECTORY / PHASE / name if smoke else research_run_directory(PHASE, name)


class Pairs:
    """Uniform random access to the 20k aligned training pairs."""

    def __init__(self, source: str, seed: int) -> None:
        self.random = np.random.default_rng(seed)
        self.arrays = {
            key: [np.load(DATA / f"{key}_{i:03d}.npy", mmap_mode="r") for i in range(32)]
            for key in ("ay", source)
        }
        for arrays in self.arrays.values():
            assert [len(array) for array in arrays] == [629] * 31 + [501]
        self.source = source

    def read(self, key: str, indices: np.ndarray) -> torch.Tensor:
        """[B] indices to FP32 CUDA [B,C,H,W] means before AR11 normalization."""
        shards = self.arrays[key]
        batch = np.stack([shards[i // 629][i % 629] for i in indices])
        return torch.from_numpy(batch).pin_memory().to("cuda", non_blocking=True).float()

    def draw(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Source [B,C,H,W] and raw Ay target [B,32,128,128], CUDA FP32."""
        indices = self.random.integers(20000, size=size)
        return self.read(self.source, indices), self.read("ay", indices)


class Coordinates:
    def __init__(self, source: str) -> None:
        self.source = source
        self.stats = load_file(DATA / f"{source}.safetensors", device="cuda")

    def prepare(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw [B,C,H,W] to normalized source and HR base [B,32,128,128], FP32."""
        table = self.stats
        if self.source == "low":
            source = (inputs - table["center"]) / table["scale"]
            return source, functional.interpolate(
                source, scale_factor=2, mode="bilinear", align_corners=False
            )
        source = (inputs - table["source_center"]) / table["source_scale"]
        base = functional.conv2d(inputs, table["kernel"], table["bias"], padding=1)
        if self.source == "qwen":
            base = functional.pixel_shuffle(base, 2)
        return source, (base - table["center"]) / table["scale"]

    def residual(self, target: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """Raw target and normalized base [B,32,128,128] to unit-scale residual of same shape."""
        return (target - self.stats["center"] - base * self.stats["scale"]) / self.stats["residual"]

    def restore(self, residual: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """Residual and normalized base [B,32,128,128] to raw Ay means of same shape."""
        return residual * self.stats["residual"] + base * self.stats["scale"] + self.stats["center"]


class Sampler:
    """Euler inference with one source encoding per trajectory and static CUDA graph replay."""

    def __init__(self, model: nn.Module, source: str, settings: dict) -> None:
        self.model = model.eval().requires_grad_(False).to("cuda", torch.bfloat16)
        for block in getattr(self.model, "blocks", ()):
            block.compile(dynamic=False, fullgraph=True)
        self.parameters = sum(p.numel() for p in model.parameters())
        self.settings = settings
        self.coordinates = Coordinates(source)
        self.batch = 0

    def capture(self, features: torch.Tensor, base: torch.Tensor) -> None:
        """Capture a velocity call on fixed BF16 source features and base [B,32,128,128]."""
        self.batch = len(base)
        self.features, self.base = features.clone(), base.clone()
        self.samples = torch.zeros_like(base)
        self.sigmas = torch.ones(self.batch, device="cuda")
        arguments = (self.samples, self.sigmas, self.features, self.base)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.model.velocity(*arguments)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self.model.velocity(*arguments)

    @torch.no_grad()
    def __call__(self, inputs: torch.Tensor, steps: int) -> torch.Tensor:
        """Source [B,C,H,W] to raw [B,32,128,128] Ay means, FP32 CUDA."""
        source, base = self.coordinates.prepare(inputs)
        features = self.model.source_encoder(source.bfloat16())
        if self.batch != len(inputs):
            self.capture(features, base.bfloat16())
        self.features.copy_(features)
        self.base.copy_(base)
        generator = torch.Generator(device="cuda").manual_seed(self.settings["seed"])
        samples = (
            torch.randn(base.shape, device="cuda", generator=generator)
            * self.settings["temperature"]
        )
        times = torch.linspace(1, 0, steps + 1, device="cuda")
        shift = self.settings["shift"]
        times = shift * times / (1 + (shift - 1) * times)
        for current, delta in zip(times[:-1], times.diff()):
            self.samples.copy_(samples)
            self.sigmas.copy_(current.expand(len(inputs)))
            self.graph.replay()
            samples.add_(delta * self.output.float())
        return self.coordinates.restore(samples, base)


class Experiment(ABC):
    source = "low"
    steps = 30
    shift = 2.0
    efforts: tuple[int, ...]

    @abstractmethod
    def get_name(self) -> str: ...

    def directory(self, smoke: bool = False) -> Path:
        return directory(self.get_name(), smoke)

    @abstractmethod
    def train(self, smoke_mode: bool = False) -> None: ...

    @abstractmethod
    def sampler(self, effort: int, settings: dict, smoke: bool) -> Sampler: ...
