"""Controlled decoder distillation, with optional DINOv2 feature matching on training RGB only."""

from typing import TYPE_CHECKING

import torch
from multiscale_v1 import FrameBatch, unpack_frame
from multitrain_v1 import train as multiscale_train
from reconstruction_v2 import TAGS, Update
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY
from stdev.weights import weight_path

if TYPE_CHECKING:
    from interface import Plan


def teacher_for(plan: "Plan") -> nn.Module | None:
    """A frozen, previous Taiga decoder of the same encoder family."""
    number = plan.options.get("teacher")
    if number is None:
        return None
    if number >= plan.number:
        raise ValueError(number)
    trial = load_run(RESEARCH_DIRECTORY / "ar12_taiga" / "runs" / f"run_{number:04d}.py")
    if trial.source != plan.source:
        raise ValueError("Teacher and student must share the native input representation")
    checkpoint = plan.options.get("teacher_weights", "model")
    model = trial.plan.build(initialize=False)
    model.load_state_dict(
        load_file(trial.plan.output() / "checkpoints" / f"{checkpoint}.safetensors"), strict=True
    )
    return (
        model.to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
        .requires_grad_(False)
        .eval()
    )


def render(model: nn.Module, codes: Tensor, frame: Tensor, origins: Tensor) -> Tensor:
    """Local/full normalized NCHW means and [B,2] pixel offsets to [B,3,H,W] signed FP32 RGB."""
    if hasattr(model, "decode_crop"):
        return model.decode_crop(codes, frame, origins).float()
    return model(codes, frame).float()


class Semantic(nn.Module):
    """Match patch-token directions at four depths of a fixed DINOv2-S backbone."""

    def __init__(self) -> None:
        super().__init__()
        from transformers import Dinov2Model

        self.network = Dinov2Model.from_pretrained(
            weight_path("dinov2_small").parent, local_files_only=True
        )
        self.network.requires_grad_(False).eval().to(dtype=torch.bfloat16)
        self.register_buffer("center", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("scale", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def patches(self, pixels: Tensor) -> tuple[Tensor, ...]:
        """Signed RGB [B,3,H,W] with H,W divisible by 256 to per-region [N,256,384] unit tokens."""
        batch, _, height, width = pixels.shape
        if height % 256 or width % 256:
            raise ValueError("DINO regions require multiples of 256")
        regions = pixels.view(batch, 3, height // 256, 256, width // 256, 256)
        regions = regions.permute(0, 2, 4, 1, 3, 5).reshape(-1, 3, 256, 256)
        resized = functional.interpolate(regions, size=224, mode="bilinear", align_corners=False)
        values = ((resized * 0.5 + 0.5) - self.center) / self.scale
        states = self.network(values.to(torch.bfloat16), output_hidden_states=True).hidden_states
        return tuple(
            functional.normalize(states[level][:, 1:].float(), dim=-1) for level in (3, 6, 9, 12)
        )

    def forward(self, prediction: Tensor, image: Tensor) -> Tensor:
        """Signed RGB [B,3,H,W] pairs to scalar mean cosine distance over DINO features."""
        generated = self.patches(prediction)
        target = self.patches(image)
        return torch.stack(
            [1 - (a * b).sum(-1).mean() for a, b in zip(generated, target, strict=True)]
        ).mean()


class TeachingUpdate(Update):
    """Teacher reconstruction and optional teacher-independent feature matching to real RGB."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        self.teacher = teacher_for(plan)
        self.mix = plan.options.get("teacher_fraction", 1.0)
        self.semantic_weight = plan.options.get("dino", 0.0)
        self.semantic = Semantic().cuda() if self.semantic_weight else None
        if not 0 <= self.mix <= 1:
            raise ValueError(self.mix)

    def step(self, batch: FrameBatch) -> Tensor:
        """Clean means, RGB bytes and origins from FrameBatch to 12 detached scalar metrics."""
        self.optimizer.zero_grad(set_to_none=True)
        if self.critic is not None:
            self.challenger.zero_grad(set_to_none=True)
        image, codes, frame, origins = unpack_frame(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            target = image
            teacher_error = image.new_zeros(())
            if self.teacher is not None:
                with torch.no_grad():
                    taught = render(self.teacher, codes, frame, origins).clamp(-1, 1)
                teacher_error = (taught - image).abs().mean()
                target = image.lerp(taught, self.mix)
            prediction = render(self.model, codes, frame, origins)
            pixel = (prediction - target).abs().mean()
            distance, generator, hinge, band, sliced = self.objective(prediction, target)
            semantic = (
                self.semantic(prediction, image)
                if self.semantic is not None
                else image.new_zeros(())
            )
        loss = (
            self.plan.options.get("pixel", 1.0) * pixel
            + self.plan.perceptual * distance
            + self.adversarial * generator
            + self.objective.band * band
            + self.objective.quantile * sliced
            + self.semantic_weight * semantic
        )
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        critic_norm = pixel.new_zeros(())
        if self.critic is not None:
            hinge.backward()
            critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.challenger.step()
        self.optimizer.step()
        psnr = -10 * ((prediction.detach() - image).square().mean() / 4).log10()
        return torch.stack(
            (
                loss,
                pixel,
                distance,
                band,
                sliced,
                generator,
                hinge,
                norm,
                critic_norm,
                psnr,
                teacher_error,
                semantic,
            )
        ).detach()


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=TeachingUpdate, tags=(*TAGS, "teacher_l1", "semantic"))
