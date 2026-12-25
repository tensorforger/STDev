"""Recalibrate manual detail in the masked HFF branch while preserving the default output."""

import json
from pathlib import Path

import torch
from crops_v1 import enlarge
from data_v1 import Batch
from interface import Plan
from photos_v5 import PhotoInputs
from reconstruction_v1 import optimizer_for
from robust_v10 import AyStress
from routes import Upscale, checkpoint, initial_upscaler
from safetensors import safe_open
from torch import Tensor
from training_v1 import run


def verify(reference: Path, destination: Path) -> list[str]:
    """Every unmasked inference tensor, including the null HFF embedding, must be identical."""
    with (
        safe_open(reference, framework="pt") as before,
        safe_open(destination, framework="pt") as after,
    ):
        if set(before.keys()) != set(after.keys()):
            raise ValueError(destination)
        updated = [
            name
            for name in before.keys()
            if not torch.equal(before.get_tensor(name), after.get_tensor(name))
        ]
    if not updated or not all(
        name.startswith("ema.conditioning.hff_projection.") for name in updated
    ):
        raise ValueError(updated)
    return updated


class Calibrate(AyStress):
    """Use matched Gaussian noise to transfer the change caused by enabling a manual HFF value."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        if (
            plan.upscaler is None
            or self.critic is not None
            or not self.options["replay_hff"]
            or self.options["modes"] != {"single": 1.0}
        ):
            raise ValueError("Only calibrate an existing upscaler on single-pass RGB pairs")
        self.model.requires_grad_(False)
        self.upscaler.model.conditioning.hff_projection.requires_grad_(True)
        self.parameters = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optimizer_for(self.model, self.rate)
        self.optimizers = [self.optimizer]
        self.reference = Upscale(initial_upscaler(plan.size))
        self.fixed["original"] = self.reference.model

    def detail(self, codes: Tensor) -> Tensor:
        """Raw BCHW Ay codes to normalized Immerkaer levels [B] for the decoded crop."""
        with torch.autocast("cuda", enabled=False):
            return self.feature(self.ay(codes).add(1).mul(0.5).clamp(0, 1))

    def objective_terms(self, batch: Batch) -> tuple[Tensor, ...]:
        """Scalar normalized latent and RGB response errors. All unconditioned predictions are detached."""
        raw = self.source(batch)
        noise = self.noise(batch.size.batch, 48, batch.size.crop // 8)
        labels = torch.rand(len(raw), device=raw.device)
        value = 0.32 + (labels - 0.32) * self.live
        with torch.no_grad():
            prior = enlarge(self.reference, raw, noise, batch.origins)
            guided = enlarge(self.reference, raw, noise, batch.origins, value)
            current = enlarge(self.upscaler, raw, noise, batch.origins)
        output = enlarge(self.upscaler, raw, noise, batch.origins, value)
        scale = self.options.get("response_scale", 1.0)
        delta = output - current - scale * (guided - prior)
        error = delta[:, :32] / self.upscaler.stats["residual"][:, :32]
        latent = error.abs().mean()
        zero = latent.new_zeros(())
        distance = zero
        if self.options.get("perceptual", 0):
            with torch.no_grad():
                target = self.detail(current) + scale * (self.detail(guided) - self.detail(prior))
            gap = self.detail(output) - target.clamp(0, 1)
            distance = gap.square().mean()
        statistic = -10 * error.detach().square().mean().clamp_min(1e-12).log10()
        return latent, distance, zero, zero, zero, zero, zero, statistic

    def save(self, directory: Path, step: int, weights: str) -> None:
        super().save(directory, step, weights)
        source = checkpoint(
            self.plan.upscaler, "upscaler", self.options.get("upscaler_weights", "ema")
        )
        changed = verify(source, directory / f"upscaler_{weights}.safetensors")
        (directory / f"calibrated_{weights}.json").write_text(json.dumps(changed, indent=2) + "\n")


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Calibrate, PhotoInputs)
