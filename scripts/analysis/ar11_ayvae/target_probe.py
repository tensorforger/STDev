"""Run a deterministic frozen translator with its training-only regression on actual Ay codes."""

import hashlib
import json
import os
import sys
from pathlib import Path

from stdev.benchmark.run_files import load_run

sys.path.insert(0, str(Path(__file__).parent))
from fit_target_readout import ROOT, Readout, folder_for


class Probe:
    def __init__(self) -> None:
        self.parent = os.environ["AR11_PARENT"]
        self.checkpoint = os.getenv("AR11_WEIGHTS", "model")
        if not self.parent.isdecimal() or len(self.parent) != 4:
            raise ValueError(self.parent)
        self.model = load_run(ROOT / "runs" / f"run_{self.parent}.py")
        self.base = folder_for(self.parent, self.model.source, self.checkpoint)
        self.steps = int(os.environ["AR11_CALLS"])
        self.label = json.loads((self.base / "summary.json").read_text())["selected"][
            str(self.steps)
        ]
        self.record = json.loads((self.base / f"{self.label}.json").read_text())
        self.source = self.model.source
        self.efforts = self.model.efforts
        sigma = self.record["sigma"]
        self.shift = sigma / (1 - sigma) if sigma else 1.0

    def get_name(self) -> str:
        return Path(__file__).stem

    def directory(self, smoke: bool = False) -> Path:
        return self.base / self.label / ("smoke" if smoke else "full")

    def train(self, smoke_mode: bool = False) -> None:
        raise RuntimeError("Calibrate the readout with fit_target_readout.py")

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Readout:
        path = self.model.directory() / "checkpoints" / f"{self.checkpoint}.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.record["teacher"]:
            raise ValueError("The projection is specific to its checkpoint")
        if settings["steps"] != self.steps or settings["shift"] != self.shift:
            raise ValueError("Use the times selected during calibration")
        settings.update(
            run=self.model.get_name(),
            weights=self.checkpoint,
            sampler="regression to Ay codes",
            readout=self.label,
            temperature=0.0,
        )
        return Readout(self.model.sampler(effort, settings, False), self.record)
