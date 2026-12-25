"""Stable AR13 contract for translation, one-step enlargement and their joint fine-tunes."""

import importlib
from dataclasses import dataclass, field
from pathlib import Path

from stdev.paths import DEV_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

PHASE = "ar13_recursive"


@dataclass(frozen=True)
class Plan:
    """A run starts from a pair of released checkpoints or named fine-tunes."""

    number: int
    label: str
    source: str
    task: str
    size: int = 100
    calls: int = 1
    parent: int | None = None
    translator: int | None = None
    upscaler: int | None = None
    trainer: str = "training_v1"
    steps: int = 2400
    rate: float = 2e-5
    warmup: int = 160
    seed: int = 18617
    batch: int = 2
    crop: int = 512
    options: dict = field(default_factory=dict)
    tests: tuple[str, ...] = ()
    count: int = 192

    def __post_init__(self) -> None:
        if self.task not in ("translator", "upscaler", "joint", "through"):
            raise ValueError(self.task)
        if self.calls not in (1, 4) or self.size not in (20, 100, 500):
            raise ValueError(self)
        if self.steps < 24 or self.steps % 8 or self.crop % 64 or self.count not in (192, 1000):
            raise ValueError(self)
        if any(
            n is not None and n >= self.number
            for n in (self.parent, self.translator, self.upscaler)
        ):
            raise ValueError(self)

    @property
    def name(self) -> str:
        return f"run_{self.number:04d}"

    @property
    def train_translation(self) -> bool:
        return self.task in ("translator", "joint", "through")

    @property
    def train_upscale(self) -> bool:
        return self.task in ("upscaler", "joint")

    def output(self, smoke: bool = False) -> Path:
        folder = DEV_DIRECTORY / PHASE / "smoke" if smoke else RESEARCH_OUTPUTS_DIRECTORY / PHASE
        return folder / self.name


class Experiment:
    plan: Plan

    def get_name(self) -> str:
        return self.plan.name

    def train(self, smoke_mode: bool) -> None:
        importlib.import_module(self.plan.trainer).train(self.plan, smoke_mode)
