"""Evaluate calibrated analytic output projections on the unchanged full Axis protocol."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from fit_readout import DESTINATION, PHASE, full_directory, project

ROOT = RESEARCH_DIRECTORY / PHASE
sys.path.insert(0, str(ROOT))
from interface import Sampler


class Readout:
    def __init__(self, engine: Sampler, record: dict, device: str = "cuda") -> None:
        self.engine = engine
        self.record = record
        values = load_file(
            DESTINATION / record.get("directory", "") / f"{record['label']}.safetensors",
            device=device,
        )
        self.weight = values["weight"]
        self.bias = values["bias"]
        self.parameters = engine.parameters + self.weight.numel() + self.bias.numel()

    @torch.no_grad()
    def __call__(self, inputs: torch.Tensor, steps: int) -> torch.Tensor:
        """FP32 source [B,C,H,W] to raw Ay means [B,32,128,128] after one or two calls."""
        engine = self.engine
        if steps != self.record["calls"]:
            if steps != 1:
                raise ValueError(steps)
            return engine(inputs, 1)
        source, base = engine.coordinates.prepare(inputs)
        features = engine.model.source_encoder(source.bfloat16())
        if engine.batch != len(inputs):
            engine.capture(features, base.bfloat16())
        engine.features.copy_(features)
        engine.base.copy_(base)
        generator = torch.Generator(device=base.device).manual_seed(engine.settings["seed"])
        noise = (
            torch.randn(base.shape, device=base.device, generator=generator)
            * engine.settings["temperature"]
        )
        engine.samples.copy_(noise)
        engine.sigmas.fill_(1)
        engine.graph.replay()
        first = engine.output.to(torch.float32, copy=True)
        values = [noise, first]
        if steps == 2:
            sigma = self.record["sigma"]
            engine.samples.copy_(noise + (sigma - 1.0) * first)
            engine.sigmas.fill_(sigma)
            engine.graph.replay()
            values.append(engine.output.float())
        residual = project(torch.cat(values, dim=1), self.weight, self.bias)
        return engine.coordinates.restore(residual, base)


class Probe:
    def __init__(self) -> None:
        self.parent = os.getenv("AR11_FULL_PARENT", "0000")
        if not (len(self.parent) == 4 and self.parent.isdecimal()):
            raise ValueError(self.parent)
        self.model = load_run(ROOT / "runs" / f"run_{self.parent}.py")
        self.base = DESTINATION
        self.checkpoint = "model"
        self.label = os.environ["AR11_READOUT"]
        if "AR11_FULL_PARENT" in os.environ:
            self.checkpoint = os.getenv("AR11_WEIGHTS", "model")
            self.base = full_directory(self.parent, self.model.source, self.checkpoint)
            if self.label in ("1", "2"):
                self.label = json.loads((self.base / "summary.json").read_text())["selected"][
                    self.label
                ]
        if not re.fullmatch(r"(scalar|diagonal|dense|spatial)_0(\.[0-9]+)?", self.label):
            raise ValueError(self.label)
        self.record = json.loads((self.base / f"{self.label}.json").read_text())
        self.source = self.model.source
        self.efforts = self.model.efforts
        self.steps = self.record["calls"]
        sigma = self.record["sigma"]
        self.shift = sigma / (1 - sigma) if sigma else 1.0

    def get_name(self) -> str:
        return Path(__file__).stem

    def directory(self, smoke: bool = False) -> Path:
        return self.base / self.label / ("smoke" if smoke else "full")

    def train(self, smoke_mode: bool = False) -> None:
        raise RuntimeError("Run fit_readout.py on training crops to fit the projection")

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Readout:
        path = self.model.directory() / "checkpoints" / f"{self.checkpoint}.safetensors"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == self.record["teacher"]
        if (
            settings["steps"] != self.steps
            or settings["shift"] != self.shift
            or settings["weights"] not in ("model", self.checkpoint)
            or self.record.get("checkpoint", "model") != self.checkpoint
        ):
            raise ValueError("The projection is specific to the calibrated time points and teacher")
        settings.update(
            run=self.model.get_name(),
            weights=self.checkpoint,
            sampler="linear readout",
            readout=self.label,
        )
        return Readout(self.model.sampler(effort, settings, False), self.record)
