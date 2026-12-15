"""Evaluation-only model adapter for short, corrected Euler trajectories on the frozen AR11 benchmark."""

import os
import sys
from pathlib import Path

import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = "ar11_ayvae"
ROOT = RESEARCH_DIRECTORY / PHASE
sys.path.insert(0, str(ROOT))

from interface import Sampler


class Trajectory:
    """A two-step linear multistep sampler. A correction of 0.5 gives variable-step Adams–Bashforth."""

    def __init__(self, engine: Sampler, correction: float) -> None:
        self.engine = engine
        self.parameters = engine.parameters
        self.correction = correction

    @torch.no_grad()
    def __call__(self, inputs: torch.Tensor, steps: int) -> torch.Tensor:
        """FP32 CUDA source [B,C,H,W] to raw Ay means [B,32,128,128] at the requested call count."""
        engine = self.engine
        source, base = engine.coordinates.prepare(inputs)
        features = engine.model.source_encoder(source.bfloat16())
        if engine.batch != len(inputs):
            engine.capture(features, base.bfloat16())
        engine.features.copy_(features)
        engine.base.copy_(base)
        generator = torch.Generator(device=base.device).manual_seed(engine.settings["seed"])
        samples = (
            torch.randn(base.shape, device=base.device, generator=generator)
            * engine.settings["temperature"]
        )
        times = torch.linspace(1.0, 0.0, steps + 1, device=base.device)
        shift = engine.settings["shift"]
        times = shift * times / (1 + (shift - 1) * times)
        previous = previous_delta = None
        for current, delta in zip(times[:-1], times.diff()):
            engine.samples.copy_(samples)
            engine.sigmas.copy_(current.expand(len(inputs)))
            engine.graph.replay()
            velocity = engine.output.to(torch.float32, copy=True)
            estimate = velocity
            if previous is not None and self.correction:
                estimate = velocity + self.correction * (delta / previous_delta) * (
                    velocity - previous
                )
            samples.add_(delta * estimate)
            previous, previous_delta = velocity, delta
        return engine.coordinates.restore(samples, base)


class Probe:
    """Use the original network and reference loader. Write diagnostics to the analysis directory."""

    def __init__(self) -> None:
        self.parent = os.getenv("AR11_PARENT", "0000")
        if not (len(self.parent) == 4 and self.parent.isdecimal()):
            raise ValueError(self.parent)
        self.model = load_run(ROOT / "runs" / f"run_{self.parent}.py")
        self.correction = float(os.getenv("AR11_CORRECTION", "0.5"))
        self.source = self.model.source
        self.efforts = self.model.efforts
        self.steps = self.model.steps
        self.shift = self.model.shift

    def get_name(self) -> str:
        return Path(__file__).stem

    def directory(self, smoke: bool = False) -> Path:
        return (
            ANALYSIS_OUTPUTS_DIRECTORY
            / PHASE
            / "solver_probe"
            / self.parent
            / ("smoke" if smoke else "full")
        )

    def train(self, smoke_mode: bool = False) -> None:
        raise RuntimeError("The sampler probe has no training path")

    def sampler(self, effort: int, settings: dict, smoke: bool) -> Trajectory:
        settings.update(
            run=self.model.get_name(),
            sampler="Adams-Bashforth 2" if self.correction == 0.5 else "Corrected Euler",
            correction=self.correction,
        )
        return Trajectory(self.model.sampler(effort, settings, False), self.correction)
