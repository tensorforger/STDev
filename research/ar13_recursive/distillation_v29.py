"""Match a recursive teacher at the exact states reached by a smaller deployed student."""

import torch
from chroma_v24 import Registered
from crops_v1 import crop_spatial, enlarge
from data_v1 import Batch
from detail_v25 import Inputs
from directional_v26 import Directional
from interface import Plan
from privileged_v9 import Lesson
from routes import Upscale, checkpoint
from torch import Tensor
from training_v1 import run


def latent_distance(prediction: Tensor, reference: Tensor, scale: Tensor) -> Tensor:
    """Measure normalized distance on the RGB part of the raw Ay output.

    prediction, reference: [B,48,H,W] raw Ay latents before rounding or decoding.
    scale: [1,48,1,1] positive channel scales from the existing student checkpoint.
    result: a scalar loss with gradients to prediction only.
    """
    if (
        prediction.shape != reference.shape
        or prediction.shape[1] != 48
        or scale.shape != (1, 48, 1, 1)
    ):
        raise ValueError((prediction.shape, reference.shape, scale.shape))
    difference = prediction[:, :32].float() - reference.detach()[:, :32].float()
    return (difference / scale.detach()[:, :32]).abs().mean()


class Student(Registered):
    """Use the same corrupted observations, student samples, output offsets and final Gaussian."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        teacher = self.options["distill_from"]
        if plan.size not in (20, 100) or not 0 <= teacher < plan.number:
            raise ValueError("Choose a smaller student and an earlier 500M teacher")
        if self.options.get("transfer") or self.options["distill"] <= 0:
            raise ValueError("Only one teacher loss is permitted here")
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.guide = Upscale(checkpoint(teacher, "upscaler"))
        self.fixed["guide"] = self.guide.model
        if sum(p.numel() for p in self.guide.model.parameters()) < 400_000_000:
            raise ValueError("Expected a 500M Ay upscaler")

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Return raw [B,48,h,w] Ay predictions and a scalar transfer cost on the final pass."""
        self.input_view = None
        if not isinstance(batch, Lesson):
            return super().render(batch)
        state = self.observation(batch)
        size = batch.size.crop
        noise = self.noise(batch.size.batch, 48, size // 8)
        with torch.no_grad():
            goal = enlarge(self.guide, state, noise, batch.origins)
            if self.penalty:
                previous = crop_spatial(state, batch.origins, size // 16, size // 16, 16)
                self.input_view = self.ay(previous)
        prediction = enlarge(self.upscaler, state, noise, batch.origins)
        cost = latent_distance(prediction, goal, self.upscaler.stats["scale"])
        return prediction, self.options["distill"] * cost


class WithDirection(Student, Directional):
    """Retain directional feedback if it is active for the comparison student."""


def train(plan: Plan, smoke: bool) -> None:
    trainer = WithDirection if plan.options.get("carry_weight") else Student
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, trainer, Inputs)
