"""Use an extra recursive step beyond 4×, anchored by a measured boundary or an EMA prediction."""

from dataclasses import replace

import torch
from crops_v1 import crop_spatial, enlarge
from data_v1 import Batch, Mixture, groups
from interface import Plan
from objectives_v4 import UpscalerObjective
from photos_v5 import include_photos
from torch import Tensor
from torch.nn import functional
from training_v1 import run


class Rollouts(Mixture):
    """The 4× ground truth is the last observed frame before a third enlargement."""

    def __init__(self, plan: Plan) -> None:
        entries = []
        for mode, ratio in plan.options["modes"].items():
            if not ratio:
                continue
            options = {
                **plan.options,
                **plan.options.get(mode + "_options", {}),
                "modes": {mode: ratio},
            }
            for pool in groups(replace(plan, options=options)):
                if mode == "project":
                    if pool.size.alpha or pool.size.crop != 512:
                        raise ValueError("Use opaque 512×512 windows at the 4× boundary")
                    entries.append(pool)
                else:
                    entries.extend(include_photos(pool, options))
        super().__init__(plan, entries)


class Horizon(UpscalerObjective):
    """On-policy state distribution with a stop-gradient boundary after the second pass."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        self.teacher = {
            "model." + key: value
            for key, value in self.average.ema_model["upscaler"].state_dict().items()
        }
        self.teacher.update(
            {
                "model." + key: value
                for key, value in self.average.ema_model["upscaler"].named_buffers()
            }
        )
        self.anchor = float(self.options.get("ema_anchor", 0.0))
        if not 0 <= self.anchor <= 1:
            raise ValueError(self.anchor)

    def transition(self, state: Tensor, noise: Tensor, teacher: bool) -> Tensor:
        """Raw Ay [B,48,h,w] with Gaussian [B,48,2h,2w] to the next latent of the same size as noise."""
        with torch.no_grad():
            if teacher:
                enlarged = torch.func.functional_call(
                    self.upscaler, self.teacher, (state, noise), strict=True
                )
            else:
                enlarged = self.upscaler(state, noise)
            if self.options.get("restore_opaque", False):
                return self.ay.complete(enlarged[:, :32])
            return enlarged

    def objective_terms(self, batch: Batch) -> tuple[Tensor, ...]:
        """Final 8× RGB is scored only after projection onto the aligned 4× reference crop."""
        if batch.size.mode != "project":
            return super().objective_terms(batch)
        shape = batch.size
        first_noise = self.noise(shape.batch, 48, shape.side // 16)
        second_noise = self.noise(shape.batch, 48, shape.side // 8)
        source = self.source(batch)
        smooth = self.options.get("ema_rollout", False)
        first = self.transition(source, first_noise, smooth)
        second = self.transition(first, second_noise, smooth)
        displacement = (
            torch.randint(0, 9, batch.origins.shape, device="cuda") - 4
        ) * self.live.long()
        offset = 128 + 32 * displacement
        origins = batch.origins + offset
        target = (
            crop_spatial(batch.image.permute(0, 3, 1, 2), offset, 256, 256, 1)
            .float()
            .div(127.5)
            .sub(1)
        )
        if self.anchor:
            with torch.no_grad():
                reference = second if smooth else self.transition(first, second_noise, True)
                native = self.ay(crop_spatial(reference, origins, 32, 32, 8))
                target = target.lerp(native, self.anchor)
        noise = self.noise(shape.batch, 48, 64)
        result = enlarge(self.upscaler, second, noise, origins * 2)
        prediction = self.ay(result)
        opacity = self.ay.alpha(shape.side // 4, shape.side // 4).expand(shape.batch, -1, -1, -1)
        opacity = crop_spatial(opacity, origins * 2, 64, 64, 8)
        scale = self.upscaler.stats["scale"]
        auxiliary = (
            self.options.get("opaque", 0.01)
            * ((result[:, 32:] - opacity) / scale[:, 32:]).abs().mean()
        )
        if self.prior is not None:
            with torch.no_grad():
                prior = enlarge(self.prior, second, noise, origins * 2)
            auxiliary = (
                auxiliary + self.options["prior"] * ((result - prior) / scale).square().mean()
            )
        if self.quality is not None:
            auxiliary = auxiliary + self.options["quality"] * self.quality(prediction)
        low = functional.avg_pool2d(prediction, 2)
        pixel = (low - target).abs().mean()
        feature, generator, hinge, moments, cosine = self.objective(low, target)
        psnr = -10 * ((low.detach() - target).square().mean() / 4).clamp_min(1e-12).log10()
        return pixel, feature, generator, hinge, moments, cosine, auxiliary, psnr


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Horizon, Rollouts)
