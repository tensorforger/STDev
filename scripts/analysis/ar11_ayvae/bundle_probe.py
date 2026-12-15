"""Measure the reloaded local deployment file with the same AR11 inference engine."""

import json
import os
import sys
from pathlib import Path

from stdev.benchmark.run_files import load_run

sys.path.insert(0, str(Path(__file__).parent))
from bundle import DESTINATION, Sampler, load_bundle, run_path
from family_bundle import EFFORTS, family_path, load_family


class Probe:
    steps = 1
    shift = 1.0

    def __init__(self) -> None:
        self.parent = os.environ["AR11_PARENT"]
        run = load_run(run_path(self.parent))
        self.efforts = run.efforts
        self.source = run.source
        self.module = sys.modules[run.get_name()]
        if run.steps != 1:
            raise ValueError("Only one-step models can use the fixed time conversion")

    def get_name(self) -> str:
        return Path(__file__).stem

    def directory(self, smoke: bool = False) -> Path:
        return DESTINATION / self.parent / ("smoke" if smoke else "full")

    def train(self, smoke_mode: bool = False) -> None:
        raise RuntimeError("The bundle has no training path")

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Sampler:
        if settings["steps"] != 1:
            raise ValueError("The fixed time conditioning requires one step")
        if self.efforts == EFFORTS:
            path = family_path(self.parent, settings["weights"])
            wrapper = load_family(path, effort=effort).paths[str(effort)]
        else:
            if settings["weights"] != "model":
                raise ValueError("Only the final weights are packed for a single model")
            path = DESTINATION / f"{self.parent}_{effort}_affine.safetensors"
            wrapper = load_bundle(path)
        factory = self.module.EndpointSampler if wrapper.endpoint else Sampler
        if wrapper.deterministic:
            settings.update(temperature=0.0, deterministic=True)
        sampler = factory(wrapper.network, self.source, settings)
        sampler.coordinates = wrapper.coordinates
        metadata = json.loads(path.with_suffix(".json").read_text())
        settings.update(
            run=f"run_{self.parent}", bundle=path.name, bundle_sha256=metadata["sha256"]
        )
        return sampler
