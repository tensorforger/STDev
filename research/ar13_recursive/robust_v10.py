"""Stress the actual latent input directly, alongside separate native decode and re-encode simulations."""

from dataclasses import replace

import torch
from crops_v1 import enlarge
from data_v1 import Batch
from interface import Plan
from privileged_v9 import Aligned, Privileged
from torch import Tensor
from torch.nn import functional
from training_v1 import run
from transfer_v7 import Paths, Transfer

from stdev.hff.immerkaer import (
    IMMERKAER_KERNEL,
    IMMERKAER_QUANTILES,
    IMMERKAER_SCALE,
    LUMINANCE_WEIGHTS,
    estimate_immerkaer,
)


def corrupt(x: Tensor, active: Tensor, settings: dict) -> Tensor:
    """Perturb normalized FP32 [B,C,h,w] codes with spatial and channel errors, disabled at capture."""
    if not settings:
        return x
    probability = settings.get("probability", 0.15)
    intensity = settings.get("sigma", 0.05)
    edges = settings.get("gain", 0.1)
    if not 0 <= probability <= 1 or min(intensity, edges) < 0:
        raise ValueError(settings)
    batch, channels, height, width = x.shape
    options = {"device": x.device, "dtype": torch.float32}
    apply, strength, sign = torch.rand(3, batch, 1, 1, 1, **options).unbind()
    strength = strength.square() * (apply < probability) * active
    fine = torch.randn(x.shape, **options)
    blocks = torch.randn(batch, channels, max(1, height // 4), max(1, width // 4), **options)
    medium = functional.interpolate(blocks, (height, width), mode="bilinear", align_corners=False)
    bias = torch.randn(batch, channels, 1, 1, **options)
    stochastic = intensity * (0.78 * fine + 0.82 * medium + 0.17 * bias)
    local = functional.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    sharpen = edges * (2 * sign - 1) * (x - local)
    return x + strength * (stochastic + sharpen)


class NativeStress(Transfer):
    """Native perturbations independent of the training image and of structured evaluation faults."""

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Use the same RGB target for the perturbed source and translated [B,48,h,w] output."""
        applicable = batch.size.mode.split("_", 1)[0] in self.options.get(
            "stress_modes", ["single", "recursive"]
        )
        if applicable and not batch.size.alpha:
            codes = corrupt(batch.codes.float(), self.live, self.options["stress"])
            batch = replace(batch, codes=codes)
        return super().render(batch)


class AyStress(Privileged):
    """Test the same intervention on the raw translated channels. Keep opacity intact."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if self.options.get("replay_hff"):
            self.kernel = torch.tensor(IMMERKAER_KERNEL, device="cuda").view(1, 1, 3, 3)
            self.luma = torch.tensor(LUMINANCE_WEIGHTS, device="cuda").view(1, 3, 1, 1)
            self.table = torch.tensor(IMMERKAER_QUANTILES, device="cuda")
            levels = torch.linspace(0, 1, 64, device="cuda")
            index = torch.arange(32, device="cuda")
            pattern = ((index[:, None] + index[None, :]) % 2).float()
            samples = (
                (levels.square()[:, None, None, None] * pattern).expand(-1, 3, -1, -1).contiguous()
            )
            torch.testing.assert_close(self.feature(samples), estimate_immerkaer(samples))

    def feature(self, pixels: Tensor) -> Tensor:
        """Unit FP32 [B,3,H,W] RGB to normalized HFF [B], with all constants resident during capture."""
        gray = (pixels * self.luma).sum(1, keepdim=True)
        raw = IMMERKAER_SCALE * functional.conv2d(gray, self.kernel).abs().mean((1, 2, 3))
        table = self.table
        lower = (torch.searchsorted(table, raw, right=True) - 1).clamp(0, table.numel() - 2)
        alpha = (raw - table[lower]) / (table[lower + 1] - table[lower]).clamp_min(1e-12)
        return ((lower + alpha) / (table.numel() - 1)).clamp(0, 1)

    def source(self, batch: Batch) -> Tensor:
        """Raw full-frame [B,48,h,w] Ay codes, perturbed in calibrated RGB units only."""
        raw = super().source(batch)
        if batch.size.alpha or batch.size.mode not in self.options.get(
            "stress_modes", ["single", "recursive"]
        ):
            return raw
        if not self.options.get("stress"):
            return raw
        stats = self.upscaler.stats
        scale, center = stats["scale"][:, :32], stats["center"][:, :32]
        codes = (raw[:, :32] - center) / scale
        changed = corrupt(codes, self.live, self.options["stress"])
        return torch.cat((raw[:, :32] + (changed - codes) * scale, raw[:, 32:]), 1)

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Optional supervised HFF replay on a single 2× crop, paired with a scalar zero."""
        if batch.size.mode != "replay" or not self.options.get("replay_hff"):
            return super().render(batch)
        if batch.size.alpha:
            raise ValueError("Use opaque sources for the HFF estimate")
        target = batch.image.permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", enabled=False):
            value = self.feature(target)
        raw = self.source(batch)
        noise = self.noise(batch.size.batch, 48, batch.size.crop // 8)
        output = enlarge(self.upscaler, raw, noise, batch.origins, value)
        return output, output.new_zeros(())


def train(plan: Plan, smoke: bool) -> None:
    implementation, inputs = {"through": (NativeStress, Paths), "upscaler": (AyStress, Aligned)}[
        plan.task
    ]
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, implementation, inputs)
