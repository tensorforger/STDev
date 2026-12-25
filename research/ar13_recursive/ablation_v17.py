"""Measure which part must move during a continuation with identical primary and replay draws."""

from dataclasses import asdict, replace
from pathlib import Path

import torch
from coupled_v11 import Coupled, CoupledInputs
from data_v1 import Batch
from interface import Plan
from rehearsal_v8 import Joint, Rehearsal
from routes import export
from torch import Tensor
from training_v1 import Update, run

from stdev.training.ema import ModelEMA


def isolate(trainer: Update, plan: Plan) -> None:
    """Keep the same FP32 initialization and forward kernels as joint training for both frozen paths."""
    trainer.plan = plan
    if plan.task not in ("through", "upscaler", "joint"):
        raise ValueError(plan.task)
    for name in list(trainer.active):
        trainable = plan.train_upscale if name == "upscaler" else plan.train_translation
        if trainable:
            continue
        network = trainer.model.pop(name)
        network.requires_grad_(False)
        trainer.fixed[name] = network
        del trainer.active[name]
    for group in trainer.optimizer.param_groups:
        group["params"] = [parameter for parameter in group["params"] if parameter.requires_grad]
    trainer.optimizer.param_groups[:] = [
        group for group in trainer.optimizer.param_groups if group["params"]
    ]
    trainer.parameters = [parameter for parameter in trainer.parameters if parameter.requires_grad]
    if not trainer.parameters or any(
        p.requires_grad for m in trainer.fixed.values() for p in m.parameters()
    ):
        raise RuntimeError("Unexpected active parameters")
    trainer.average = ModelEMA(
        trainer.model, decay=trainer.options.get("ema", 0.98), warmup_updates=12
    )
    if trainer.options.get("phase"):
        trainer.objective.period = trainer.options.get("period", 16)


class Single(Joint):
    """Replay a one-translator continuation with either part frozen or a stopped interface."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(replace(plan, task="joint"))
        isolate(self, plan)

    def upscaled(self, batch: Batch, values: Tensor, live: bool) -> Tensor:
        """Raw [B,48,h,w] codes to [B,48,s,s]. A zero gradient keeps AdamW's step clock aligned."""
        if live and self.options.get("stop_feedback"):
            values = values.detach() + 0.0 * values
        return super().upscaled(batch, values, live)


class Shared(Coupled):
    """Replay the two-translator experiment with an identical third scene and optimizer schedule."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(replace(plan, task="joint"))
        isolate(self, plan)
        if self.options.get("translation_blocks"):
            for model in [self.translator.model, self.peer.model]:
                model.checkpointed_blocks = self.options["translation_blocks"]

    def save(self, directory: Path, step: int, weights: str) -> None:
        """When the student is frozen, export only the two translators and preserve their source IDs."""
        if self.plan.train_upscale:
            super().save(directory, step, weights)
            return
        for name in ("translator", "peer"):
            part = self.active[name]
            data = asdict(self.plan)
            variant = weights
            if name == "peer":
                settings = self.options["peer"]
                data["primary"] = (data["source"], data["calls"], data["translator"])
                data.update(
                    source=settings["source"], calls=self.peer.calls, translator=settings["run"]
                )
                variant = "peer_" + weights
            network = self.average.ema_model[name] if weights == "ema" else part.model
            export(
                directory / f"translator_{variant}.safetensors",
                part.path,
                network,
                part.stats,
                dict(plan=data, part="translator", step=step, weights=variant),
            )


def train(plan: Plan, smoke: bool) -> None:
    trainer, data = (Shared, CoupledInputs) if "peer" in plan.options else (Single, Rehearsal)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, trainer, data)
