"""Record intermediate EMA candidates during a longer continuation without changing the optimizer."""

from dataclasses import asdict

import torch
from consistency_v12 import Simulations
from interface import Plan
from privileged_v9 import Aligned
from response_v15 import Response
from routes import export
from standalone_v16 import Standalone
from training_v1 import Update, run


def milestone(trainer: Update, step: int, steps: int) -> None:
    """Save the completed EMA before scheduling the next eight updates, including I/O in timing."""
    if steps == 24:
        return
    for name, target in trainer.plan.options.get("milestones", {}).items():
        if name not in ("early", "middle") or target % 8 or not 0 < target < steps:
            raise ValueError((name, target))
        if step != target:
            continue
        for part, component in trainer.active.items():
            destination = trainer.plan.output() / "checkpoints" / f"{part}_{name}.safetensors"
            if destination.exists():
                raise FileExistsError(destination)
            info = dict(plan=asdict(trainer.plan), part=part, step=step, weights=name)
            export(
                destination, component.path, trainer.average.ema_model[part], component.stats, info
            )
            print("Saved", name, part, step, flush=True)


class LongTranslator(Standalone):
    """Keep the standalone and translated losses identical to the shorter studies."""

    def schedule(self, step: int, steps: int) -> float:
        milestone(self, step, steps)
        return super().schedule(step, steps)


class LongUpscaler(Response):
    """Track both the recursive training curve and the retention of the detail control."""

    def schedule(self, step: int, steps: int) -> float:
        milestone(self, step, steps)
        return super().schedule(step, steps)


def train(plan: Plan, smoke: bool) -> None:
    trainer, inputs = {
        "through": (LongTranslator, Simulations),
        "upscaler": (LongUpscaler, Aligned),
    }[plan.task]
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, trainer, inputs)
