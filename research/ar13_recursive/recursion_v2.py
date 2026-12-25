"""Supervised recursion and a one-step extension beyond the last observed target."""

from dataclasses import replace

import cv2
import numpy as np
import torch
from crops_v1 import enlarge
from data_v1 import Batch, Mixture, Pool, groups, read
from inputs import TRAIN, filename
from interface import Plan
from routes import Upscale, initial_upscaler
from torch import Tensor, nn
from torch.nn import functional
from training_v1 import Update, run

from stdev.weights import weight_path


class Boundary(Pool):
    """Provide only the last measured resolution for cross-scale examples."""

    def target(self, row: int) -> np.ndarray:
        """Byte RGB on the supervision boundary, repeated into aligned output coordinates."""
        side = self.size.side
        low = read(filename(TRAIN, self.pixels, side // 2))[row]
        return cv2.resize(low, (side, side), interpolation=cv2.INTER_NEAREST)


class Inputs(Mixture):
    """Specify a separate input mix per objective, keeping the same underlying screened indices."""

    def __init__(self, plan: Plan) -> None:
        entries = []
        for mode, proportion in plan.options.get("modes", {"single": 1.0}).items():
            if proportion == 0:
                continue
            settings = {
                **plan.options,
                **plan.options.get(mode + "_options", {}),
                "modes": {mode: proportion},
            }
            for item in groups(replace(plan, options=settings)):
                if mode == "project":
                    if item.size.alpha:
                        raise ValueError("Cross-scale crops require opaque training pairs")
                    item = Boundary(
                        item.source, item.size, item.weight, item.pixels, item.codes, item.limit
                    )
                entries.append(item)
        super().__init__(plan, entries)


class Quality(nn.Module):
    """Frozen CLIP directional score supplementary to source fidelity, with no text generation."""

    def __init__(self) -> None:
        super().__init__()
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

        directory = weight_path("clip_large_14").parent
        model = CLIPModel.from_pretrained(directory, local_files_only=True, dtype=torch.float32)
        model.requires_grad_(False).eval()
        processor = CLIPImageProcessor.from_pretrained(directory, local_files_only=True)
        tokenizer = CLIPTokenizer.from_pretrained(directory, local_files_only=True)
        prompts = ["Good photo.", "Bad photo.", "Sharp photo.", "Blurry photo."]
        tokens = tokenizer(prompts, padding=True, return_tensors="pt")
        features = functional.normalize(
            model.text_projection(model.text_model(**tokens).pooler_output), dim=1
        )
        self.register_buffer("directions", (features[::2] - features[1::2]).T.contiguous())
        self.register_buffer("center", torch.tensor(processor.image_mean)[None, :, None, None])
        self.register_buffer("scale", torch.tensor(processor.image_std)[None, :, None, None])
        self.vision = model.vision_model.bfloat16()
        self.projection = model.visual_projection.bfloat16()

    def forward(self, pixels: Tensor) -> Tensor:
        """A scalar contrast loss on signed RGB patches [B,3,H,W] at multiples of 256."""
        batch, _, height, width = pixels.shape
        patches = pixels.reshape(batch, 3, height // 256, 256, width // 256, 256)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(-1, 3, 256, 256)
        unit = (
            functional.interpolate(patches, (224, 224), mode="bilinear", align_corners=False) * 0.5
            + 0.5
        )
        values = ((unit - self.center) / self.scale).bfloat16()
        hidden = self.vision(pixel_values=values).pooler_output
        vector = functional.normalize(self.projection(hidden).float(), dim=-1)
        return functional.softplus(-50 * (vector @ self.directions).float()).mean()


class Recursive(Update):
    """Use the student's own previous step with explicit stop-gradient or full unrolling."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        self.prior = None
        self.quality = None
        if self.options.get("prior", 0.0):
            self.prior = Upscale(initial_upscaler(plan.size))
            self.fixed["base"] = self.prior.model
        if self.options.get("quality", 0.0):
            self.quality = Quality().cuda().eval().requires_grad_(False)
        if plan.task != "upscaler":
            raise ValueError("The recursive intervention holds translation fixed")

    def expanded(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Raw [B,48,h,w] prediction for the last crop and optional scalar latent prior."""
        config = batch.size
        side = config.side // 16
        source = self.source(batch)
        first_noise = self.noise(config.batch, 48, side)
        propagate = self.options.get("unroll", False)
        with torch.set_grad_enabled(propagate):
            first = self.upscaler(source, first_noise)
        if self.options.get("restore_opaque", False):
            first = self.ay.complete(first[:, :32])
        final_noise = self.noise(config.batch, 48, config.crop // 8)
        result = enlarge(self.upscaler, first, final_noise, batch.origins)
        prior = result.new_zeros(())
        if self.prior is not None and batch.size.mode in self.options.get(
            "prior_modes", ["project"]
        ):
            with torch.no_grad():
                frozen = enlarge(self.prior, first.detach(), final_noise, batch.origins)
            delta = (result - frozen) / self.upscaler.stats["scale"]
            prior = self.options["prior"] * delta.square().mean()
        return result, prior

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Raw [B,48,h,w] prediction, with auxiliary prior and optional conditional noise."""
        if batch.size.mode in ("recursive", "project"):
            return self.expanded(batch)
        if batch.size.mode == "replay":
            raw = self.source(batch)
            scale = self.upscaler.stats["scale"]
            noise = self.noise(len(raw), 48, raw.shape[-1])
            strength = torch.rand(len(raw), 1, 1, 1, device=raw.device) * self.options.get(
                "corruption", 0.2
            )
            noise[:, 32:] = 0
            raw = raw + noise * scale * strength
            target_noise = self.noise(len(raw), 48, batch.size.crop // 8)
            return enlarge(self.upscaler, raw, target_noise, batch.origins), raw.new_zeros(())
        return super().render(batch)

    def objective_terms(self, batch: Batch) -> tuple[Tensor, ...]:
        """Scalar metrics from a direct or down-projected paired comparison, with optional quality loss."""
        if batch.size.mode != "project":
            return super().objective_terms(batch)
        raw, auxiliary = self.render(batch)
        prediction, truth, opacity = self.paired(batch, raw)
        low = functional.avg_pool2d(prediction, 2)
        target = truth[:, :, ::2, ::2].contiguous(memory_format=torch.channels_last)
        pixel = (low - target).abs().mean()
        feature, generator, hinge, distribution, semantic = self.objective(low, target)
        if self.quality is not None:
            auxiliary = auxiliary + self.options["quality"] * self.quality(prediction)
        psnr = -10 * ((low.detach() - target).square().mean() / 4).clamp_min(1e-12).log10()
        return pixel, feature, generator, hinge, distribution, semantic, auxiliary + opacity, psnr


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Recursive, Inputs)
