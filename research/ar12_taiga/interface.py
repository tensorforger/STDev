"""Stable Taiga run contract. Each experiment selects a versioned backend and trainer."""

import importlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor, nn

from stdev.paths import DEV_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

PHASE = "ar12_taiga"
Decoder = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class Plan:
    """Explicit comparison, architecture, initialization, optimizer and wall clock."""

    number: int
    source: str
    label: str
    effort: str = "medium"
    parent: int | None = None
    initial: int | None = None
    checkpoint: str = "model"
    architecture: str = "pyramid_v1"
    network: dict = field(default_factory=dict)
    trainer: str = "reconstruction_v1"
    options: dict = field(default_factory=dict)
    seconds: int = 1200
    rate: float = 3e-4
    warmup: int = 400
    batch: int = 16
    crop: int = 256
    perceptual: float = 0.25
    gram: float = 0.6
    seed: int = 9601

    def __post_init__(self) -> None:
        if self.source not in ("h3", "flux") or self.effort not in ("low", "medium", "high"):
            raise ValueError(self)
        if self.initial is not None and self.initial >= self.number:
            raise ValueError(self.initial)

    @property
    def name(self) -> str:
        return f"run_{self.number:04d}"

    def output(self, smoke: bool = False) -> Path:
        base = DEV_DIRECTORY / PHASE / "smoke" if smoke else RESEARCH_OUTPUTS_DIRECTORY / PHASE
        return base / self.name

    def build(self, initialize: bool = True) -> nn.Module:
        backend = importlib.import_module(self.architecture)
        model = backend.build(self, initialize)
        if initialize and self.initial is not None:
            folder = RESEARCH_OUTPUTS_DIRECTORY / PHASE / f"run_{self.initial:04d}"
            ancestor = json.loads((folder / "plan.json").read_text())
            if ancestor["source"] != self.source:
                raise ValueError("An ancestor must use the same encoder")
            weights = load_file(folder / "checkpoints" / f"{self.checkpoint}.safetensors")
            if hasattr(backend, "initialize"):
                backend.initialize(model, weights, self)
            else:
                model.load_state_dict(weights, strict=True)
        return model


class Experiment:
    """Training and decoding hooks for the shared launcher and Axis evaluator."""

    plan: Plan

    def get_name(self) -> str:
        return self.plan.name

    @property
    def source(self) -> str:
        return self.plan.source

    def train(self, smoke_mode: bool) -> None:
        plan = self.plan
        folder = plan.output(smoke_mode)
        if not smoke_mode and (folder / "checkpoints" / "model.safetensors").exists():
            raise FileExistsError(f"Refusing to replace a completed run at {folder}")
        (folder / "checkpoints").mkdir(exist_ok=True, parents=True)
        (folder / "plan.json").write_text(json.dumps(asdict(plan), indent=2) + "\n")
        trainer = importlib.import_module(plan.trainer)
        with torch.cuda.stream(torch.cuda.Stream()):
            trainer.train(plan, smoke_mode)

    def decoder(self, checkpoint: str, smoke: bool) -> tuple[Decoder, dict]:
        """Return FP32 CUDA [B,C,h,w] clean means → [B,3,H,W] RGB in nominal unit range."""
        plan = self.plan
        folder = plan.output(smoke)
        filename = folder / "checkpoints" / f"{checkpoint}.safetensors"
        model = plan.build(initialize=False)
        model.load_state_dict(load_file(filename), strict=True)
        backend = importlib.import_module(plan.architecture)
        inference, metadata = backend.renderer(model, plan)
        training = json.loads((folder / "training.json").read_text())
        info = dict(
            weights=f"Taiga {self.get_name()} {checkpoint}",
            label=f"#{plan.number:04d} {plan.label}",
            effort=plan.effort,
            parameters=sum(p.numel() for p in model.parameters()),
            training_seconds=training["seconds"],
            steps=training["steps"],
            sampler="direct",
        )
        return inference, info | metadata
