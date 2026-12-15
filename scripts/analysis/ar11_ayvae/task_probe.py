"""Measure a shared local AR11 model loaded from a single multitask bundle."""

import hashlib
import json
import os
import sys
from pathlib import Path

from stdev.benchmark.run_files import load_run

sys.path.insert(0, str(Path(__file__).parent))
from readout_probe import Readout, Sampler
from task_bundle import DESTINATION, TaskModel, load_tasks, run_path


class EmbeddedReadout(Readout):
    """Use the affine output tensors packaged inside the shared checkpoint."""

    def __init__(self, engine: Sampler, bundle: TaskModel, source: str) -> None:
        self.engine = engine
        self.record = dict(calls=2, sigma=bundle.tasks[source]["sigma"])
        self.weight = getattr(bundle, source + "_weight")
        self.bias = getattr(bundle, source + "_bias")
        self.parameters = engine.parameters + self.weight.numel() + self.bias.numel()


class Probe:
    def __init__(self) -> None:
        self.parent = os.environ["AR11_PARENT"]
        run = load_run(run_path(self.parent))
        self.efforts = run.efforts
        self.source = run.source
        self.path = DESTINATION / f"{self.parent}_tasks.safetensors"
        self.record = json.loads(self.path.with_suffix(".json").read_text())
        if self.record["sha256"] != hashlib.sha256(self.path.read_bytes()).hexdigest():
            raise ValueError(f"{self.path} has changed since conversion")
        self.task = self.record["tasks"][self.source]
        self.steps = 2 if self.task["kind"] == "readout" else 1
        sigma = self.task.get("sigma")
        self.shift = sigma / (1 - sigma) if sigma else 1.0

    def get_name(self) -> str:
        return Path(__file__).stem

    def directory(self, smoke: bool = False) -> Path:
        return DESTINATION / self.parent / self.source / ("smoke" if smoke else "full")

    def train(self, smoke_mode: bool = False) -> None:
        raise RuntimeError("The fixed time export has no training path")

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Sampler | EmbeddedReadout:
        if (settings["steps"], settings["shift"], settings["weights"]) != (
            self.steps,
            self.shift,
            "model",
        ) or effort not in self.efforts:
            raise ValueError("Choose the exact time grid and weights of the bundle")
        bundle = load_tasks(self.path)
        if bundle.tasks[self.source] != self.task:
            raise ValueError("The task metadata do not match")
        settings.update(
            run=f"run_{self.parent}", bundle=self.path.name, bundle_sha256=self.record["sha256"]
        )
        if self.task["kind"] == "deterministic":
            settings.update(temperature=0.0, deterministic=True)
        engine = Sampler(bundle.network, self.source, settings)
        engine.coordinates = bundle.coordinates[self.source]
        if self.steps == 2:
            settings.update(sampler="linear readout", readout=self.task["label"])
            return EmbeddedReadout(engine, bundle, self.source)
        return engine
