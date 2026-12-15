"""Measure a fixed training-only latent color correction after one-step compact inference."""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Callable

import torch
from safetensors.torch import load_file

from stdev.benchmark.run_files import load_run

sys.path.insert(0, str(Path(__file__).parent))
from color_shift import ROOT, folder_for


class OffsetSampler:
    def __init__(
        self, engine: Callable[[torch.Tensor, int], torch.Tensor], parameters: int, folder: Path
    ) -> None:
        self.engine = engine
        self.bias = load_file(folder / "offset.safetensors", device="cuda")["bias"]
        self.parameters = parameters + self.bias.numel()

    @torch.no_grad()
    def __call__(self, source: torch.Tensor, steps: int) -> torch.Tensor:
        """Raw Ay means [B,32,64,64] to raw Ay predictions [B,32,128,128] with a fixed per-channel shift."""
        return self.engine(source, steps) + self.bias


class Probe:
    steps = 1
    shift = 1.0
    source = "low"

    def __init__(self) -> None:
        name = os.environ["AR11_PARENT"]
        effort = int(os.getenv("AR11_EFFORT", "5"))
        self.efforts = (effort,)
        self.checkpoint = os.getenv("AR11_WEIGHTS", "model")
        self.base = folder_for(name, self.checkpoint, effort)
        self.model = load_run(ROOT / f"run_{name}.py")
        self.info = json.loads((self.base / "summary.json").read_text())

    def get_name(self) -> str:
        return Path(__file__).stem

    def directory(self, smoke: bool = False) -> Path:
        return self.base / ("smoke" if smoke else "full")

    def train(self, smoke_mode: bool = False) -> None:
        raise RuntimeError("Run color_shift.py with --fit instead")

    def sampler(self, effort: int, settings: dict, smoke: bool) -> OffsetSampler:
        path = self.model.directory() / "checkpoints" / f"{self.checkpoint}.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.info["sha256"]:
            raise ValueError("This offset was fit to a different checkpoint")
        if effort != self.info["effort"] or settings["steps"] != 1 or settings["temperature"] != 1:
            raise ValueError("The fixed offset was calibrated for one step at unit noise")
        settings.update(run=self.model.get_name(), weights=self.checkpoint, color_shift=True)
        engine = self.model.sampler(effort, settings, False)
        return OffsetSampler(engine, engine.parameters, self.base)
