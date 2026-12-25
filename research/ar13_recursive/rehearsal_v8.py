"""Keep an upscaler usable outside a jointly tuned pair by mixing in a second independent scene."""

from collections import Counter
from dataclasses import dataclass, replace

import torch
from crops_v1 import enlarge
from data_v1 import Batch, Mixture, Stage, groups
from interface import Plan
from objectives_v4 import TranslatorObjective
from photos_v5 import include_photos
from torch import Tensor
from training_v1 import run


@dataclass
class Pair:
    """One sample seen through the live translator and one already in Ay space."""

    primary: Batch
    other: Batch


class PairedStage:
    """One captured graph consumes both independently seeded staging buffers."""

    def __init__(self, primary: Stage, other: Stage) -> None:
        self.primary = primary
        self.other = other
        self.size = replace(primary.size, batch=primary.size.batch + other.size.batch)
        if (primary.size.crop, primary.size.alpha) != (other.size.crop, other.size.alpha):
            raise ValueError("Joint loss needs compatible crops")

    @property
    def counts(self) -> Counter:
        return self.primary.counts + Counter(
            {"fixed_" + k: v for k, v in self.other.counts.items()}
        )

    def load(self, destination: Pair | None = None) -> Pair:
        if destination is None:
            return Pair(self.primary.load(), self.other.load())
        self.primary.load(destination.primary)
        self.other.load(destination.other)
        return destination

    def close(self) -> None:
        self.primary.close()
        self.other.close()


class Rehearsal(Mixture):
    """Count both examples per update, even when only the upscaler sees the second example."""

    def __init__(self, plan: Plan) -> None:
        primary = []
        for mode, fraction in plan.options["modes"].items():
            if mode not in ("translate", "single", "recursive"):
                raise ValueError(mode)
            settings = {
                **plan.options,
                **plan.options.get(mode + "_options", {}),
                "modes": {mode: fraction},
            }
            for item in groups(replace(plan, options=settings)):
                primary.extend(include_photos(item, settings))
        super().__init__(plan, primary)
        for index, stage in enumerate(self.stages):
            size = stage.size
            settings = plan.options["partner"]
            mode = settings.get("tasks", {}).get(size.mode, "single")
            if size.alpha:
                mode = "single"
            if mode not in ("single", "recursive"):
                raise ValueError(mode)
            side = "rgba" if size.alpha else str(size.side)
            options = {
                **settings,
                **settings.get(mode + "_options", {}),
                "scales": {side: 1.0},
                "modes": {mode: 1.0},
            }
            second = replace(
                plan,
                source="ay",
                task="upscaler",
                options=options,
                batch=options.get("batch", plan.batch),
            )
            entries = []
            for pool in groups(second):
                entries.extend(include_photos(pool, options))
            partner = Stage(entries[0].size, entries, plan.seed + 4000 + index)
            self.stages[index] = PairedStage(stage, partner)
            self.sizes[index] = self.stages[index].size


class Joint(TranslatorObjective):
    """A shared upscaler receives the paired terminal RGB gradient and a separate replay gradient."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if plan.task != "joint":
            raise ValueError("Joint rehearsal needs both active components")

    def upscaled(self, batch: Batch, values: Tensor, live: bool) -> Tensor:
        """Raw [B,48,h,w] Ay to the final [B,48,H/8,W/8] crop after one or two passes."""
        size = batch.size
        if size.mode == "recursive":
            random = self.noise(size.batch, 48, size.side // 16)
            with torch.set_grad_enabled(live or self.options.get("unroll", False)):
                values = self.upscaler(values, random)
            if self.options.get("restore_opaque", False):
                values = self.ay.complete(values[:, :32])
        noise = self.noise(size.batch, 48, size.crop // 8)
        return enlarge(self.upscaler, values, noise, batch.origins)

    def objective_terms(self, batch: Pair) -> tuple[Tensor, ...]:
        """Two matched signed RGB pairs are combined into one feature and adversarial loss."""
        control = batch.primary
        if control.size.mode == "translate":
            translated, _ = self.render(control)
        else:
            translated = self.upscaled(control, self.source(control), True)
        enlarged = self.upscaled(batch.other, batch.other.codes.float(), False)
        first = self.paired(control, translated)
        second = self.paired(batch.other, enlarged)
        prediction = torch.cat((first[0], second[0]))
        target = torch.cat((first[1], second[1]))
        error = prediction - target
        feature, generator, hinge, moments, cosine = self.objective(prediction, target)
        psnr = -10 * (error.detach().square().mean() / 4).clamp_min(1e-12).log10()
        penalty = (first[2] * len(translated) + second[2] * len(enlarged)) / (
            len(translated) + len(enlarged)
        )
        return error.abs().mean(), feature, generator, hinge, moments, cosine, penalty, psnr


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Joint, Rehearsal)
