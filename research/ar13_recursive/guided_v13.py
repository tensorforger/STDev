"""Teach the translator how a fixed upscaler reacts to clean inputs from the native Ay encoder."""

import torch
from consistency_v12 import Consistent
from crops_v1 import enlarge
from data_v1 import Batch
from interface import Plan
from privileged_v9 import Lesson, Matched
from robust_v10 import corrupt
from routes import Upscale, initial_upscaler
from torch import Tensor
from training_v1 import run
from transfer_v7 import Paths


class Paired(Paths):
    """Pair the last enlargement stage with a direct half-size encoding of the same image."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        modes = plan.options.get("guide_modes", ["single", "recursive"])
        if not set(modes) <= {"single", "recursive"} or plan.options.get("consistency"):
            raise ValueError("Use a direct Ay reference on enlargement steps alone")
        for i, stage in enumerate(self.stages):
            mode = stage.size.mode.split("_", 1)[0]
            if mode in modes and not stage.size.alpha:
                self.stages[i] = Matched(stage, plan.seed + i)


class Guided(Consistent):
    """Use either the direct code or the corresponding upscale with identical Gaussian noise."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        self.regularize_input = self.options.get("guide_input", 0.0)
        self.regularize_output = self.options.get("guide_output", 0.0)
        if min(self.regularize_input, self.regularize_output) < 0 or not max(
            self.regularize_input, self.regularize_output
        ):
            raise ValueError("Provide a positive guide weight")
        self.guide = None
        if guide_size := self.options.get("guide_size"):
            self.guide = Upscale(initial_upscaler(guide_size))
            self.fixed["guide"] = self.guide.model

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Raw [B,48,h,w] upscale and a scalar distance to a detached clean-input teacher."""
        if not isinstance(batch, Lesson):
            return super().render(batch)
        shape = batch.size
        mode, key = shape.mode.rsplit("_", 1)
        consumer = self.consumers[key]
        codes = batch.codes.float()
        if mode in self.options.get("stress_modes", ["single", "recursive"]):
            codes = corrupt(codes, self.live, self.options["stress"])
        noise = self.noise(
            shape.batch, 48 if self.translator.rgba else 32, shape.side // shape.factor // 8, True
        )
        state = self.ay.complete(
            self.translator(codes, noise, self.options.get("gradient_calls", 1))
        )
        if mode == "recursive":
            state = consumer(state, self.noise(shape.batch, 48, shape.side // 16))
            if self.options.get("restore_opaque", False):
                state = self.ay.complete(state[:, :32])
        clean = batch.teacher.codes.float()
        scale = consumer.stats["scale"][:, :32]
        cost = state.new_zeros(())
        if self.regularize_input:
            cost = (
                cost
                + self.regularize_input * ((state[:, :32] - clean[:, :32]) / scale).abs().mean()
            )
        final_noise = self.noise(shape.batch, 48, shape.crop // 8)
        if self.regularize_output:
            with torch.no_grad():
                target = enlarge(self.guide or consumer, clean, final_noise, batch.origins)
        output = enlarge(consumer, state, final_noise, batch.origins)
        if self.regularize_output:
            cost = (
                cost
                + self.regularize_output * ((output[:, :32] - target[:, :32]) / scale).abs().mean()
            )
        return output, cost


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Guided, Paired)
