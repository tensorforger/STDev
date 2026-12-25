"""Tie noisy translations to the clean path with common noise, and optionally trade compute for memory."""

from dataclasses import replace

import torch
from crops_v1 import enlarge
from data_v1 import Batch, Pool, Stage, read
from inputs import TRAIN, filename
from interface import Plan
from photos_v5 import PHOTOS, Photos
from privileged_v9 import Aligned, Lesson, Matched
from robust_v10 import AyStress, NativeStress, corrupt
from routes import FrozenAy, Translation
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from training_v1 import run
from transfer_v7 import Paths


class Decode(nn.Module):
    """Recompute the deterministic frozen decoder in backward. All opacity draws stay outside."""

    def __init__(self, decoder: FrozenAy) -> None:
        super().__init__()
        self.decoder = decoder

    def complete(self, codes: Tensor) -> Tensor:
        """Append opaque channels to raw [B,32,h,w] or keep all [B,48,h,w] channels."""
        return self.decoder.complete(codes)

    def alpha(self, height: int, width: int) -> Tensor:
        """Encoded fully opaque [1,16,h,w] with original boundary handling."""
        return self.decoder.alpha(height, width)

    def forward(self, raw: Tensor, alpha: bool = False) -> Tensor:
        """Raw [B,32 or 48,h,w] latent window to signed RGB(A) [B,3 or 4,H,W]."""
        if not raw.requires_grad or not torch.is_grad_enabled():
            return self.decoder(raw, alpha)
        return checkpoint(self.decoder, raw, alpha, use_reentrant=False, preserve_rng_state=False)


class Efficient(AyStress):
    """The same supervised and recursive losses with activation recomputation."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        self.ay = Decode(self.ay)


def clean_version(pool: Pool, source: str) -> Pool:
    """Recover the clean code for the same image, respecting partial corruption caches."""
    side = pool.size.side // pool.size.factor
    if isinstance(pool, Photos):
        target = filename(PHOTOS, source, side)
    else:
        target = filename(TRAIN, source + "_" + pool.pixels, side)
    count = min(pool.limit or len(read(pool.codes)), len(read(pool.codes)))
    if len(read(target)) < count or read(target).shape[1:] != read(pool.codes).shape[1:]:
        raise ValueError((pool.codes, target))
    return replace(pool, codes=target, source="clean", limit=count)


class CleanPaths(Matched):
    """The random crop, source choice, and row number agree exactly in the two input stages."""

    def __init__(self, stage: Stage, seed: int, source: str) -> None:
        self.size = stage.size
        self.observations = stage
        self.clean = Stage(stage.size, [clean_version(pool, source) for pool in stage.pools], seed)


class Simulations(Paths):
    """Use clean counterparts only for the selected enlargement branches."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if not plan.options.get("consistency"):
            return
        for i, stage in enumerate(self.stages):
            mode = stage.size.mode.split("_", 1)[0]
            if not stage.size.alpha and mode in plan.options.get("match_modes", ["single"]):
                if mode not in ("single", "recursive"):
                    raise ValueError(mode)
                self.stages[i] = CleanPaths(stage, plan.seed + i, plan.source)


class Consistent(NativeStress):
    """A fixed start or a detached current translator predicts a target from the clean input."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if self.options.get("recompute_decode", True):
            self.ay = Decode(self.ay)
        self.options.setdefault("stress", {})
        blocks = self.options.get("checkpointed_translation", 0)
        if not 0 <= blocks <= len(self.translator.model.blocks):
            raise ValueError(blocks)
        self.translator.model.checkpointed_blocks = blocks
        self.anchor = self.translator
        if self.options.get("initial_teacher"):
            self.anchor = Translation(self.translator.path)
            self.fixed["clean_translator"] = self.anchor.model

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Raw final [B,48,h,w] codes and a scalar consistency loss on calibrated translation channels."""
        if not isinstance(batch, Lesson):
            return super().render(batch)
        shape = batch.size
        mode, consumer = shape.mode.rsplit("_", 1)
        upscaler = self.consumers[consumer]
        codes = batch.codes.float()
        if mode in self.options.get("stress_modes", ["single", "recursive"]):
            codes = corrupt(codes, self.live, self.options.get("stress", {}))
        side = shape.side // shape.factor // 8
        noise = self.noise(shape.batch, 48 if self.translator.rgba else 32, side, True)
        with torch.no_grad():
            clean = self.anchor(batch.teacher.codes.float(), noise)
        current = self.translator(codes, noise, self.options.get("gradient_calls", 1))
        difference = ((current - clean) / self.translator.stats["scale"])[:, :32]
        cost = (
            difference.abs().mean() if self.options.get("robust_l1") else difference.square().mean()
        )
        state = self.ay.complete(current)
        if mode == "recursive":
            state = upscaler(state, self.noise(shape.batch, 48, shape.side // 16))
            if self.options.get("restore_opaque"):
                state = self.ay.complete(state[:, :32])
        final = self.noise(shape.batch, 48, shape.crop // 8)
        result = enlarge(upscaler, state, final, batch.origins)
        return result, self.options["consistency"] * cost


def train(plan: Plan, smoke: bool) -> None:
    implementation, data = {"through": (Consistent, Simulations), "upscaler": (Efficient, Aligned)}[
        plan.task
    ]
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, implementation, data)
