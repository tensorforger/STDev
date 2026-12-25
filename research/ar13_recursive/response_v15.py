"""Preserve control over texture by matching the change from the released null-HFF prediction."""

import torch
from consistency_v12 import Decode
from crops_v1 import enlarge
from data_v1 import Batch
from interface import Plan
from phase_v14 import Regularized
from privileged_v9 import Aligned
from routes import Upscale, initial_upscaler
from torch import Tensor
from training_v1 import run


class Response(Regularized):
    """Distill the teacher's high-frequency response at identical spatial positions and noise."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if self.options.get("recompute_decode"):
            self.ay = Decode(self.ay)
        self.response_weight = self.options.get("response", 0.0)
        if self.response_weight:
            if not self.options.get("replay_hff") or "replay" not in self.options["modes"]:
                raise ValueError("Use replay batches with target HFF")
            self.original = self.prior or Upscale(initial_upscaler(plan.size))
            self.fixed["response"] = self.original.model

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Predict an Ay crop [B,48,h,w] and a scalar distance in RGB residual coordinates."""
        if batch.size.mode != "replay" or not self.response_weight:
            return super().render(batch)
        if batch.size.alpha:
            raise ValueError("Use opaque crops for target HFF")
        target = batch.image.permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", enabled=False):
            value = self.feature(target)
        if jitter := self.options.get("feature_jitter"):
            offset = (torch.rand_like(value) * 2 - 1) * self.live
            value = (value + jitter * offset).clamp(0, 1)
        raw = self.source(batch)
        noise = self.noise(batch.size.batch, 48, batch.size.crop // 8)
        with torch.no_grad():
            start = enlarge(self.original, raw, noise, batch.origins)
            goal = enlarge(self.original, raw, noise, batch.origins, value)
            change = goal - start
            current = enlarge(self.upscaler, raw, noise, batch.origins)
        prediction = enlarge(self.upscaler, raw, noise, batch.origins, value)
        strength = self.options.get("response_scale", 1.0)
        error = (prediction - current - change * strength) / self.upscaler.stats["residual"]
        return prediction, self.response_weight * error[:, :32].abs().mean()


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Response, Aligned)
