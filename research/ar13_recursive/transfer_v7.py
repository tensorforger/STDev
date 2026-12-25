"""Fine-tune one translator through a mixture of fixed one- and two-pass upscaling paths."""

from dataclasses import replace

import torch
from crops_v1 import enlarge
from data_v1 import Batch, Mixture, groups
from interface import Plan
from objectives_v4 import TranslatorObjective
from photos_v5 import include_photos
from routes import Upscale, checkpoint, initial_upscaler
from torch import Tensor
from training_v1 import run


class Paths(Mixture):
    """Sample a fixed consumer independently of the input scene on enlargement tasks."""

    def __init__(self, plan: Plan) -> None:
        items = []
        for mode, weight in plan.options["modes"].items():
            if not weight:
                continue
            if mode not in ("translate", "single", "recursive"):
                raise ValueError(mode)
            options = {
                **plan.options,
                **plan.options.get(mode + "_options", {}),
                "modes": {mode: weight},
            }
            for raw in groups(replace(plan, options=options)):
                for pool in include_photos(raw, options):
                    if mode == "translate":
                        items.append(pool)
                        continue
                    choices = options.get("consumers", {str(plan.size): 1.0})
                    for consumer, fraction in choices.items():
                        if fraction:
                            geometry = replace(pool.size, mode=f"{mode}_{consumer}")
                            items.append(
                                replace(
                                    pool,
                                    size=geometry,
                                    weight=pool.weight * fraction / sum(choices.values()),
                                )
                            )
        super().__init__(plan, items)


class Transfer(TranslatorObjective):
    """Backpropagate through the final decode and any number of fixed consumers up to two passes."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if plan.task != "through":
            raise ValueError("This comparison trains the translator alone")
        self.consumers = {str(plan.size): self.upscaler}
        for mode in ("single", "recursive"):
            settings = {**self.options, **self.options.get(mode + "_options", {})}
            for size in settings.get("consumers", {}):
                if size in self.consumers:
                    continue
                number = self.options.get("consumer_runs", {}).get(size)
                if number is None:
                    path = initial_upscaler(int(size))
                else:
                    if number >= plan.number:
                        raise ValueError(number)
                    path = checkpoint(number, "upscaler")
                consumer = Upscale(path)
                self.consumers[size] = consumer
                self.fixed[f"upscaler_{size}"] = consumer.model

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Predict the last crop in raw Ay [B,48,H/8,W/8] with optional passthrough at 1×."""
        config = batch.size
        if config.mode == "translate":
            return super().render(batch)
        mode, size = config.mode.rsplit("_", 1)
        upscaler = self.consumers[size]
        values = self.source(batch)
        if mode == "recursive":
            noise = self.noise(config.batch, 48, config.side // 16)
            values = upscaler(values, noise)
            if self.options.get("restore_opaque", False):
                if config.alpha:
                    raise ValueError(config)
                values = self.ay.complete(values[:, :32])
        noise = self.noise(config.batch, 48, config.crop // 8)
        predicted = enlarge(upscaler, values, noise, batch.origins)
        return predicted, predicted.new_zeros(())


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Transfer, Paths)
