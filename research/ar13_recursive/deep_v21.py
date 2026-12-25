"""Supervise three and four actual 2× steps against an observed 1024² target."""

from copy import deepcopy
from dataclasses import replace

import torch
from data_v1 import Batch, Geometry, Mixture, Pool, groups
from inputs import TRAIN, filename
from interface import Plan
from photos_v5 import include_photos
from privileged_v9 import Lesson, Matched
from residual_v20 import Residual
from torch import Tensor
from training_v1 import run

EXTRA = {"third": 8, "fourth": 16}
SOURCES = {"deep_h3image": 0.32, "deep_flux2": 0.28, "deep_wan21": 0.2, "ay": 0.2}


def depth_pools(plan: Plan) -> list[Pool]:
    """Reuse every earlier source and add smaller observations of the same 1024² target."""
    output = []
    for mode, weight in plan.options["modes"].items():
        if not weight:
            continue
        if weight < 0:
            raise ValueError((mode, weight))
        options = {
            **plan.options,
            **plan.options.get(mode + "_options", {}),
            "modes": {mode: weight},
        }
        if mode in EXTRA:
            factor = EXTRA[mode]
            inputs = options.get("deep_sources", SOURCES)
            options["photo_sources"] = inputs
            size = Geometry(1024, factor, plan.crop, plan.batch, False, mode)
            for name, probability in inputs.items():
                if not probability:
                    continue
                share = probability * weight / sum(inputs.values())
                path = filename(TRAIN, name + "_1024", 1024 // factor)
                item = Pool(name, size, share, "1024", path)
                output.extend(include_photos(item, options))
        elif mode in ("single", "recursive", "replay"):
            for item in groups(replace(plan, options=options)):
                output.extend(include_photos(item, options))
        else:
            raise ValueError(mode)
    return output


class Inputs(Mixture):
    """Keep the same clean reference for residual interventions across all depths."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan, depth_pools(plan))
        for index, stage in enumerate(self.stages):
            if stage.size.mode != "replay" and not stage.size.alpha:
                self.stages[index] = Matched(stage, plan.seed + index)


class Deep(Residual):
    """Select the number of no-gradient passes by scale and learn on the terminal 512² window."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        self.groups = self.options.get("moment_groups", {})
        if "single" in self.groups or "replay" in self.groups:
            raise ValueError("Use the default DINO moments for one pass")
        self.moments = {
            key: deepcopy(self.distribution.moments) for key in set(self.groups.values())
        }
        self.unroll = int(self.options.get("gradient_history", 0))
        if self.unroll < 0 or self.options.get("unroll"):
            raise ValueError("Specify the number of additional gradient steps")

    def schedule(self, step: int, steps: int) -> float:
        for moments in self.moments.values():
            moments.active.fill_(1)
        return super().schedule(step, steps)

    def observation(self, batch: Lesson) -> Tensor:
        """Return raw [B,48,H/16,W/16] input to the final doubling after zero to three steps."""
        state = self.source(batch)
        apply, amount, which = torch.rand(
            3, batch.size.batch, 1, 1, 1, device=state.device
        ).unbind()
        count = batch.size.factor.bit_length() - 2
        for level in range(count):
            if level < count - self.unroll:
                state = self.intermediate(batch, state, which * self.live)
            else:
                noise = self.noise(batch.size.batch, 48, state.shape[-1] * 2)
                state = self.upscaler(state, noise)
                if self.options.get("restore_opaque"):
                    state = self.ay.complete(state[:, :32])
        gains = self.options.get("amplify", {})
        amount = gains.get(batch.size.mode, 0.0) * amount
        amount = amount * (apply < self.options.get("error_probability", 0.5))
        return self.amplify(batch, state, amount * self.live)

    def objective_terms(self, batch: Batch) -> tuple[Tensor, ...]:
        """Scalar loss terms with optional depth-specific DINO moments and naturalness emphasis."""
        mode = batch.size.mode
        standard = self.distribution.moments
        if mode in self.groups:
            self.distribution.moments = self.moments[self.groups[mode]]
        try:
            terms = super().objective_terms(batch)
        finally:
            self.distribution.moments = standard
        if mode not in EXTRA:
            return terms
        pixel, feature, generator, hinge, moments, semantic, auxiliary, psnr = terms
        return (
            pixel * self.options.get("deep_pixel", 1.0),
            feature * self.options.get("deep_feature", 1.0),
            generator * self.options.get("deep_generator", 1.0),
            hinge,
            moments * self.options.get("deep_moments", 1.0),
            semantic,
            auxiliary,
            psnr,
        )


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Deep, Inputs)
