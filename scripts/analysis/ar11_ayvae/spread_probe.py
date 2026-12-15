"""Evaluate calibrated noise on a one-step upscaler with the unchanged AR11 benchmark."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = "ar11_ayvae"
ROOT = RESEARCH_DIRECTORY / PHASE
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "spread"
sys.path.insert(0, str(ROOT))
from interface import Sampler


class Corrected:
    """Add a calibrated part of the student's input noise in normalized residual units."""

    def __init__(self, engine: Sampler, kernel: torch.Tensor) -> None:
        """Frozen [32,32,1,1] FP32 CUDA noise projection."""
        self.engine = engine
        self.kernel = kernel
        self.parameters = engine.parameters + kernel.numel()

    @torch.no_grad()
    def __call__(self, inputs: torch.Tensor, steps: int) -> torch.Tensor:
        """[B,32,64,64] raw Ay inputs to [B,32,128,128] raw Ay outputs on CUDA, one step."""
        if steps != 1:
            raise ValueError(steps)
        raw = self.engine(inputs, steps)
        correction = functional.conv2d(self.engine.samples.float(), self.kernel)
        return raw + correction * self.engine.coordinates.stats["residual"]


class Probe:
    steps = 1
    shift = 1.0
    source = "low"

    def __init__(self) -> None:
        self.parent = os.getenv("AR11_PARENT", "0015")
        if not (len(self.parent) == 4 and self.parent.isdecimal()):
            raise ValueError(self.parent)
        self.model = load_run(ROOT / "runs" / f"run_{self.parent}.py")
        self.target = os.getenv("AR11_TARGET", "0009")
        self.method = os.getenv("AR11_METHOD", "projection")
        if self.target not in ("0000", "0009") or self.method not in ("temperature", "projection"):
            raise ValueError((self.target, self.method))
        if self.model.steps != 1 or self.model.source != "low":
            raise ValueError(self.parent)
        self.efforts = (int(os.getenv("AR11_EFFORT", self.model.efforts[0])),)
        if self.efforts[0] not in self.model.efforts:
            raise ValueError(self.efforts)
        self.tag = f"{self.parent}_{self.efforts[0]}_to_{self.target}"
        self.calibration = json.loads((OUTPUT / f"{self.tag}.json").read_text())

    def get_name(self) -> str:
        return Path(__file__).stem

    def directory(self, smoke: bool = False) -> Path:
        return OUTPUT / self.tag / self.method / ("smoke" if smoke else "full")

    def train(self, smoke_mode: bool = False) -> None:
        raise RuntimeError("The projection is fitted offline")

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Sampler | Corrected:
        if settings["weights"] != "model" or settings["temperature"] != 1 or settings["steps"] != 1:
            raise ValueError(settings)
        path = self.model.directory() / "checkpoints" / "model.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.calibration["sha256"]:
            raise ValueError("Calibration was fitted to a different checkpoint")
        settings.update(parent=self.parent, matched_to=self.target, method=self.method)
        if self.method == "temperature":
            settings["temperature"] = self.calibration["best_temperature"]
        engine = self.model.sampler(effort, settings, False)
        if self.method == "temperature":
            return engine
        return Corrected(
            engine, load_file(OUTPUT / f"{self.tag}.safetensors", device="cuda")["weight"]
        )
