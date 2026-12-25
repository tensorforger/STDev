"""Replay measured translation and recursion errors relative to the clean co-registered Ay code."""

import torch
from crops_v1 import enlarge
from data_v1 import Batch
from extended_v18 import LongUpscaler
from horizon_v6 import Rollouts
from interface import Plan
from privileged_v9 import Lesson, Matched
from routes import Upscale, initial_upscaler
from torch import Tensor
from torch.nn import functional
from training_v1 import run


class PairedInputs(Rollouts):
    """Sample a clean Ay encoding at half size with exactly the same row and crop."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        for index, stage in enumerate(self.stages):
            if stage.size.mode in ("single", "recursive") and not stage.size.alpha:
                self.stages[index] = Matched(stage, plan.seed + index)


class Residual(LongUpscaler):
    """Predict from the natural or slightly exaggerated errors in the last observed frame."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if not self.options["pretranslated"] or self.options.get("teacher_loss"):
            raise ValueError("Use frozen cached inputs and an aligned clean observation")
        self.previous = None
        if self.options.get("stock_previous", 0):
            self.previous = Upscale(initial_upscaler(plan.size))
            self.fixed["previous"] = self.previous.model

    def intermediate(self, batch: Batch, state: Tensor, draw: Tensor) -> Tensor:
        """Raw [B,48,h,w] input and uniform [B,1,1,1] draw to a predicted [B,48,2h,2w] frame."""
        size = batch.size
        middle = self.noise(size.batch, 48, state.shape[-1] * 2)
        with torch.set_grad_enabled(self.options.get("unroll", False)):
            first = self.upscaler(state, middle)
        if self.previous is not None:
            with torch.no_grad():
                other = self.previous(state, middle)
            first = torch.where(draw < self.options["stock_previous"], other, first)
        if self.options.get("restore_opaque", False) and not size.alpha:
            first = self.ay.complete(first[:, :32])
        return first

    def amplify(self, batch: Lesson, state: Tensor, amount: Tensor) -> Tensor:
        """Extrapolate raw [B,48,h,w] RGB errors by [B,1,1,1] factors in calibrated units."""
        clean = batch.teacher.codes.float()
        if clean.shape != state.shape:
            raise ValueError((clean.shape, state.shape))
        scale = self.upscaler.stats["scale"][:, :32]
        error = (state.detach()[:, :32] - clean[:, :32]) / scale
        if self.options.get("smooth_error"):
            error = functional.avg_pool2d(error, 3, 1, 1, count_include_pad=False)
        limit = self.options.get("error_bound", 0.8)
        delta = (amount * error).clamp(-limit, limit) * scale
        return torch.cat((state[:, :32] + delta, state[:, 32:]), 1)

    def observation(self, batch: Lesson) -> Tensor:
        """Build the raw [B,48,H/16,W/16] condition for the final 2× pass."""
        state = self.source(batch)
        apply, amount, which = torch.rand(
            3, batch.size.batch, 1, 1, 1, device=state.device
        ).unbind()
        if batch.size.mode == "recursive":
            state = self.intermediate(batch, state, which * self.live)
        gains = self.options.get("amplify", {})
        gain = gains.get(batch.size.mode, 0.0)
        amount = gain * amount * (apply < self.options.get("error_probability", 0.5))
        return self.amplify(batch, state, amount * self.live)

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Return the final raw [B,48,h,w] crop plus a scalar auxiliary penalty."""
        if not isinstance(batch, Lesson):
            if (
                batch.size.alpha
                and batch.size.mode == "recursive"
                and self.options.get("restore_opaque")
            ):
                raise ValueError("Never erase the transparency of a supervised layer")
            return super().render(batch)
        state = self.observation(batch)
        noise = self.noise(batch.size.batch, 48, batch.size.crop // 8)
        output = enlarge(self.upscaler, state, noise, batch.origins)
        return output, output.new_zeros(())


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Residual, PairedInputs)
