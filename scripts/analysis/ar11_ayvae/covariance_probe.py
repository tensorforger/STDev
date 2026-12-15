"""Measure one deterministic call at three fixed levels of covariance matching."""

import hashlib
import json
import os
import sys
from pathlib import Path

from stdev.benchmark.run_files import load_run

sys.path.insert(0, str(Path(__file__).parent))
from fit_covariance import ROOT, STRENGTHS, Readout, folder_for


class Probe:
    steps = 1
    shift = 1.0

    def __init__(self) -> None:
        self.parent = os.environ["AR11_PARENT"]
        self.checkpoint = os.getenv("AR11_WEIGHTS", "model")
        self.label = os.environ["AR11_COVARIANCE"]
        if not self.parent.isdecimal() or len(self.parent) != 4 or self.label not in STRENGTHS:
            raise ValueError((self.parent, self.label))
        self.model = load_run(ROOT / "runs" / f"run_{self.parent}.py")
        self.source = self.model.source
        self.efforts = self.model.efforts
        self.base = folder_for(self.parent, self.source, self.checkpoint)
        self.record = json.loads((self.base / f"{self.label}.json").read_text())

    def get_name(self) -> str:
        return Path(__file__).stem

    def directory(self, smoke: bool = False) -> Path:
        return self.base / self.label / ("smoke" if smoke else "full")

    def train(self, smoke_mode: bool = False) -> None:
        raise RuntimeError("Run fit_covariance.py to calibrate the projection")

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Readout:
        path = self.model.directory() / "checkpoints" / f"{self.checkpoint}.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.record["teacher"]:
            raise ValueError("The projection is specific to its checkpoint")
        if settings["steps"] != 1 or settings["shift"] != 1:
            raise ValueError("The projection requires one evaluation")
        settings.update(
            run=self.model.get_name(),
            weights=self.checkpoint,
            sampler="covariance regression",
            readout=self.label,
            temperature=0.0,
        )
        return Readout(self.model.sampler(effort, settings, False), self.record)
