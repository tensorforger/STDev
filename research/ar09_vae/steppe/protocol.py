"""Matched Steppe 2× experiments on AR09 latents and the released FLUX.2 VAE."""

import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from stdev.benchmark.latent_upscale import SUITES
from stdev.benchmark.run_files import load_run
from stdev.paths import (
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
    research_run_directory,
)

PHASE = RESEARCH_DIRECTORY / "ar09_vae"
ARCHITECTURE = RESEARCH_DIRECTORY / "ar03_flux2" / "runs" / "run_0016.py"
SUITE = SUITES["flux2"]
TRAIN_PIXELS = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k"
TEMPORARY = DEV_DIRECTORY / "ar09_vae" / "steppe"
TRAIN_ROOT = TRAINING_DATA_DIRECTORY / "ar09_steppe_20k"
EVALUATION_ROOT = SUITE.statistics_directory / "ar09_steppe"
OUTPUT_ROOT = RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / "steppe"
TRAINING_SECONDS = 7200
CLOCK_INTERVAL = 8
SMOKE_STEPS = 16
ENCODE_BATCH = 8
EXCLUDED = (24680, 26573, 28922, 33187, 34421, 42983, 49510)

sys.path.insert(0, str(PHASE / "learnability"))
from common import get_vae as get_vae
from common import write_json as write_json


def file_digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def manifest_digest(names: list[str]) -> str:
    return hashlib.sha256(json.dumps(names).encode()).hexdigest()


def architecture() -> tuple[ModuleType, object]:
    """Load AR03 in isolation so AR09 can retain its own phase interface."""
    previous = sys.modules.pop("interface", None)
    paths = sys.path.copy()
    try:
        run = load_run(ARCHITECTURE)
        module = sys.modules[type(run).__module__]
    finally:
        sys.path[:] = paths
        sys.modules.pop("interface", None)
        if previous is not None:
            sys.modules["interface"] = previous
    assert module.PARAMETERIZATION == "residual" and module.BATCH_SIZE == 4
    assert module.NUM_SAMPLING_STEPS == 30 and module.SAMPLING_SIGMA_SHIFT == 2.0
    return module, run


@dataclass(frozen=True)
class Experiment:
    name: str
    smoke: bool

    def __post_init__(self) -> None:
        if not re.fullmatch("flux2|[0-9]{4}", self.name):
            raise ValueError(f"Unknown VAE {self.name}")

    @property
    def samples(self) -> int:
        return 64 if self.smoke else 20000

    @property
    def evaluation_samples(self) -> int:
        return 16 if self.smoke else 1000

    @property
    def training(self) -> Path:
        return (TEMPORARY / "train" if self.smoke else TRAIN_ROOT) / self.name

    @property
    def evaluation(self) -> Path:
        return (TEMPORARY / "evaluation" if self.smoke else EVALUATION_ROOT) / self.name

    @property
    def output(self) -> Path:
        return (TEMPORARY / "results" if self.smoke else OUTPUT_ROOT) / self.name

    def identity(self) -> dict:
        if self.name == "flux2":
            checkpoint = SUITE.decoder_paths["full"] / "diffusion_pytorch_model.safetensors"
        else:
            folder = research_run_directory("ar09_vae", f"run_{self.name}")
            checkpoint = folder / "checkpoints" / "model.pt"
            duration = json.loads((folder / "train.json").read_text())["seconds"]
            if not self.smoke and round(duration / 60) != 120:
                raise ValueError(f"{self.name} was trained for {duration} s")
        names = json.loads((TRAIN_PIXELS / "manifest.json").read_text())[: self.samples]
        assert len(names) == len(set(names)) == self.samples and min(EXCLUDED) >= self.samples
        axis = json.loads((SUITE.dataset_directory / "manifest.json").read_text())["sample_names"]
        assert axis == [f"{i:04d}" for i in range(1000)]
        return dict(
            version=2,
            name=self.name,
            weights=file_digest(checkpoint),
            smoke=self.smoke,
            samples=self.samples,
            train_names=manifest_digest(names),
            evaluation_samples=self.evaluation_samples,
            axis_names=manifest_digest(axis[: self.evaluation_samples]),
        )

    def statistics(self) -> dict:
        stats = json.loads((self.training / "statistics.json").read_text())
        if stats["identity"] != self.identity():
            raise ValueError(f"Cache mismatch for {self.name}")
        return stats

    def maps(self, evaluation: bool, mode: str = "c") -> tuple[np.ndarray, np.ndarray]:
        """Raw HR [N,32,128,128] and LR [N,32,64,64] means. Writers use disjoint contiguous slices."""
        assert mode in ("c", "r+", "w+")
        directory = self.evaluation if evaluation else self.training
        count = self.evaluation_samples if evaluation else self.samples
        dtype = np.float32 if evaluation else np.float16
        arrays = []
        for resolution in (1024, 512):
            path = directory / f"{resolution}.npy"
            shape = (count, 32, resolution // 8, resolution // 8)
            if mode == "w+":
                directory.mkdir(exist_ok=True, parents=True)
                array = np.lib.format.open_memmap(path, "w+", dtype=dtype, shape=shape)
            else:
                array = np.load(path, mmap_mode=mode, allow_pickle=False)
            assert array.shape == shape and array.dtype == dtype
            arrays.append(array)
        return arrays[0], arrays[1]


def scales(stats: dict, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return three per-channel [1,32,1,1] FP32 tensors for centering, scaling and residual prediction."""
    vectors = [
        torch.tensor(stats[key], dtype=torch.float32, device=device).view(1, 32, 1, 1)
        for key in ("mean", "std", "residual_std")
    ]
    center, spread, residual = vectors
    assert torch.isfinite(torch.cat(vectors)).all() and (spread > 0).all() and (residual > 0).all()
    return center, spread, residual


def set_residual_scale(module: ModuleType, stats: dict) -> None:
    """Place source and target in the same normalized HR coordinates before the AR03 flow transform."""
    _, spread, residual = scales(stats, "cpu")
    module.RESIDUAL_STD = tuple((residual / spread).flatten().tolist())
