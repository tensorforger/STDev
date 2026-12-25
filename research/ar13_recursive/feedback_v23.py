"""Learn from a frozen, stronger translation path and prevent new local color errors on reuse."""

from collections import Counter
from dataclasses import dataclass, replace

import torch
from crops_v1 import crop_spatial, enlarge
from data_v1 import Batch, Pool, Stage, read
from deep_v21 import Deep, Inputs
from interface import Plan
from privileged_v9 import Lesson, Matched
from routes import Upscale, checkpoint
from torch import Tensor
from torch.nn import functional
from training_v1 import run


def reference_input(pool: Pool) -> Pool:
    """Look up the aligned tuned observation with the same source and uncorrupted content."""
    original = pool.codes
    if not original.name.startswith(("wide_", "base_")):
        if not original.name.startswith("ay_"):
            raise ValueError(original)
        return pool
    stem = original.name.split("_", 1)[1]
    if stem.split("_")[0] in ("cycled", "drift", "relay"):
        stem = stem.split("_", 1)[1]
    target = original.with_name("wide_" + stem)
    inputs, comparison = read(original), read(target)
    limit = min(pool.limit or len(inputs), len(inputs))
    if limit > len(comparison) or inputs.shape[1:] != comparison.shape[1:]:
        raise ValueError((original, target))
    return replace(pool, source="reference", codes=target, limit=limit)


@dataclass
class Pair(Lesson):
    """A degraded and two cleaner descriptions of precisely the same scene."""

    reference: Batch


class CoupledStage:
    """Reuse the same CPU row and crop draws in a third, optional aligned stream."""

    def __init__(self, aligned: Matched, seed: int) -> None:
        self.aligned = aligned
        self.size = aligned.size
        self.reference = Stage(
            self.size, [reference_input(item) for item in aligned.observations.pools], seed
        )

    @property
    def counts(self) -> Counter:
        return self.aligned.counts

    def load(self, destination: Pair | None = None) -> Pair:
        item = self.aligned.load(destination)
        other = self.reference.load(None if destination is None else destination.reference)
        if destination is not None:
            return destination
        if not torch.equal(item.image, other.image) or not torch.equal(item.origins, other.origins):
            raise ValueError("The reference scene or crop differs")
        return Pair(item.size, item.codes, item.image, item.origins, item.teacher, other)

    def close(self) -> None:
        self.aligned.close()
        self.reference.close()


class Examples(Inputs):
    """Select supervised rollout depths for paired translation transfer."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        modes = plan.options.get("transfer", {})
        if not set(modes).issubset({"single", "recursive"}):
            raise ValueError(modes)
        for index, stage in enumerate(self.stages):
            if modes.get(stage.size.mode) and not stage.size.alpha:
                self.stages[index] = CoupledStage(stage, plan.seed + index)


def avoid_drift(previous: Tensor, current: Tensor, target: Tensor, ratio: float) -> Tensor:
    """Penalize growing errors from [B,3,H/2,W/2] to signed [B,3,H,W] RGB relative to truth."""
    if previous.shape[-2:] != tuple(s // 2 for s in current.shape[-2:]) or not 0 <= ratio <= 1:
        raise ValueError((previous.shape, current.shape, ratio))
    low = functional.avg_pool2d(current, 2)
    reference = functional.avg_pool2d(target, 2)
    before, after = (previous - reference).detach(), low - reference
    losses = []
    for stride in (2, 8, 32):
        prior = functional.avg_pool2d(before, stride).abs()
        error = functional.avg_pool2d(after, stride).abs()
        losses.append(functional.relu(error - prior * ratio).mean())
    return sum(losses) / len(losses)


class Feedback(Deep):
    """Use only the student at deployment. Its inference path is unchanged."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if self.options.get("transfer"):
            self.mentor = Upscale(checkpoint(self.options["mentor"], "upscaler"))
            self.fixed["mentor"] = self.mentor.model
            if self.previous is not None:
                raise ValueError("The previous-pass source has to match")
        self.penalty = self.options.get("drift", 0.0)
        self.input_view = None

    def conditioned(self, batch: Pair) -> tuple[Tensor, Tensor]:
        """Use equal noise for paired raw BCHW Ay inputs and return two [B,48,H/16,W/16] states."""
        source = self.source(batch)
        reference = batch.reference.codes.float()
        apply, amount, _ = torch.rand(3, batch.size.batch, 1, 1, 1, device=source.device).unbind()
        if batch.size.mode == "recursive":
            noise = self.noise(len(source), 48, source.shape[-1] * 2)
            with torch.set_grad_enabled(self.unroll > 0):
                source = self.upscaler(source, noise)
            with torch.no_grad():
                reference = self.mentor(reference, noise)
            if self.options.get("restore_opaque"):
                source = self.ay.complete(source[:, :32])
                reference = self.ay.complete(reference[:, :32])
        gain = self.options.get("amplify", {}).get(batch.size.mode, 0.0)
        amount = gain * amount * (apply < self.options.get("error_probability", 0.5))
        return self.amplify(batch, source, amount * self.live), reference

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Return a raw [B,48,h,w] Ay crop and the scalar transfer penalty."""
        self.input_view = None
        if not isinstance(batch, Lesson):
            return super().render(batch)
        if isinstance(batch, Pair):
            state, original = self.conditioned(batch)
        else:
            state = self.observation(batch)
        size = batch.size.crop
        noise = self.noise(batch.size.batch, 48, size // 8)
        prediction = enlarge(self.upscaler, state, noise, batch.origins)
        extra = prediction.new_zeros(())
        if isinstance(batch, Pair):
            with torch.no_grad():
                goal = enlarge(self.mentor, original, noise, batch.origins)
            error = (prediction - goal)[:, :32] / self.upscaler.stats["scale"][:, :32]
            extra = self.options["transfer"][batch.size.mode] * error.abs().mean()
        if self.penalty:
            with torch.no_grad():
                previous = crop_spatial(state, batch.origins, size // 16, size // 16, 16)
                self.input_view = self.ay(previous)
        return prediction, extra

    def paired(self, batch: Batch, raw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Signed [B,3,H,W] prediction and reference, plus a scalar constraint on drift."""
        prediction, reference, penalty = super().paired(batch, raw)
        if self.input_view is not None:
            drift = avoid_drift(
                self.input_view, prediction, reference, self.options.get("retention", 0.8)
            )
            penalty = penalty + self.penalty * drift
            self.input_view = None
        return prediction, reference, penalty


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Feedback, Examples)
