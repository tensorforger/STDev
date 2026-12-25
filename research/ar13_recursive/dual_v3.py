"""Constrain the translator at its own resolution while optimizing a complete 2× path."""

import torch
from crops_v1 import crop_spatial, enlarge
from data_v1 import Batch
from interface import Plan
from recursion_v2 import Inputs
from routes import Translation
from torch import Tensor
from torch.nn import functional
from training_v1 import Update, run

from stdev.pipelines.vae.loss import distance_vgg


def quadrants(image: Tensor) -> Tensor:
    """Signed RGB [B,3,2h,2w] to [4B,3,h,w] ordered quadrants without resampling."""
    batch, channels, height, width = image.shape
    cells = image.reshape(batch, channels, 2, height // 2, 2, width // 2)
    return cells.permute(0, 2, 4, 1, 3, 5).reshape(-1, channels, height // 2, width // 2)


class Both(Update):
    """Either add an explicit reconstruction term or share the feature loss across both outputs."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if self.translator is None or self.upscaler is None or not plan.train_translation:
            raise ValueError(plan)
        self.anchor = None
        if self.options.get("anchor", 0.0):
            self.anchor = Translation(self.translator.path)
            self.fixed["translator_at_start"] = self.anchor.model

    def objective_terms(self, batch: Batch) -> tuple[Tensor, ...]:
        """Return loss components for the final crop and the corresponding 1× reconstruction."""
        if batch.size.mode == "translate":
            return super().objective_terms(batch)
        size = batch.size
        channels = 48 if self.translator.rgba else 32
        noise = self.noise(size.batch, channels, size.side // 16, True)
        native = batch.codes.float()
        original = self.translator(native, noise, self.options.get("gradient_calls", 1))
        raw = self.ay.complete(original)
        levels = self.noise(size.batch, 48, size.crop // 8)
        result = enlarge(self.upscaler, raw, levels, batch.origins)
        prediction, target, auxiliary = self.paired(batch, result)
        psnr = -10 * ((prediction.detach() - target).square().mean() / 4).clamp_min(1e-12).log10()
        if self.anchor is not None:
            with torch.no_grad():
                prior = self.anchor(native, noise)
            delta = (original - prior) / self.translator.stats["scale"]
            auxiliary = auxiliary + self.options["anchor"] * delta.square().mean()
        copies = self.options.get("shared_copies", 0)
        control = self.options.get("direct", 0.0)
        if copies or control:
            extent = size.crop // 16
            small = crop_spatial(raw, batch.origins, extent, extent, 16)
            low = self.ay(small, size.alpha)
            reference = functional.avg_pool2d(target, 2)
            if size.alpha:
                alpha = (low[:, 3:] + 1) * 0.5
                ground = batch.image.permute(0, 3, 1, 2).float().div(255)
                expected = functional.avg_pool2d(ground[:, 3:], 2)
                auxiliary = (
                    auxiliary + self.options.get("alpha", 3.0) * (alpha - expected).abs().mean()
                )
                low = low[:, :3] * alpha
                reference = functional.avg_pool2d((ground[:, :3] * 2 - 1) * ground[:, 3:], 2)
            if control:
                fidelity = distance_vgg(
                    self.distribution.base.perceptual, low, reference, gram=self.options["gram"]
                )
                auxiliary = auxiliary + control * (
                    self.options["pixel"] * (low - reference).abs().mean()
                    + self.options["perceptual"] * fidelity
                )
            if copies:
                prediction = torch.cat([quadrants(prediction), *([low] * copies)])
                target = torch.cat([quadrants(target), *([reference] * copies)])
        pixel = (prediction - target).abs().mean()
        feature, generator, hinge, distribution, semantic = self.objective(prediction, target)
        return pixel, feature, generator, hinge, distribution, semantic, auxiliary, psnr


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Both, Inputs)
