"""Give the EMA teacher a clean native-scale Ay input, while training the student on chains."""

from collections import Counter
from dataclasses import dataclass, replace

import torch
from crops_v1 import enlarge
from data_v1 import Batch, Pool, Stage, read
from horizon_v6 import Horizon, Rollouts
from inputs import TRAIN, filename
from interface import Plan
from photos_v5 import PHOTOS, Photos
from routes import Upscale
from torch import Tensor, nn
from torch.nn import functional
from torchmetrics.functional.image.lpips import _normalize_tensor
from training_v1 import run


def corresponding(pool: Pool) -> Pool:
    """Direct half-size Ay encoding of the exact image indexed by a translated or recursive input."""
    target = pool.size.side // 2
    path = (
        filename(PHOTOS, "ay", target)
        if isinstance(pool, Photos)
        else filename(TRAIN, "ay_" + pool.pixels, target)
    )
    length = min(len(read(pool.codes)), pool.limit or len(read(pool.codes)))
    if len(read(path)) < length:
        raise ValueError((path, length))
    return replace(pool, source="teacher", codes=path, limit=length)


@dataclass
class Lesson(Batch):
    """A shared RGB target, a noisy or quarter-sized observation and a privileged half-size input."""

    teacher: Batch


class Matched:
    """Identical random crop and row draws, with different per-row arrays."""

    def __init__(self, observations: Stage, seed: int) -> None:
        self.size = observations.size
        self.observations = observations
        clean = [corresponding(p) for p in observations.pools]
        self.clean = Stage(self.size, clean, seed)

    @property
    def counts(self) -> Counter:
        return self.observations.counts

    def load(self, destination: Lesson | None = None) -> Lesson:
        example = self.observations.load(destination)
        target = self.clean.load(None if destination is None else destination.teacher)
        if destination is not None:
            return destination
        if not torch.equal(example.origins, target.origins) or not torch.equal(
            example.image, target.image
        ):
            raise ValueError("The clean and degraded input orders disagree")
        return Lesson(example.size, example.codes, example.image, example.origins, target)

    def close(self) -> None:
        self.observations.close()
        self.clean.close()


class Aligned(Rollouts):
    """Only request the privileged input on supervised steps with a verified matching target."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        modes = plan.options.get("teacher_modes", ["recursive"])
        if not set(modes) <= {"single", "recursive"}:
            raise ValueError(modes)
        if plan.options.get("teacher_loss", 0) > 0:
            for index, stage in enumerate(self.stages):
                if stage.size.mode in modes and not stage.size.alpha:
                    self.stages[index] = Matched(stage, plan.seed + index)


class Cropped(nn.Module):
    """Functional EMA view of the same crop operator, preserving all nonpersistent model buffers."""

    def __init__(self, operator: Upscale) -> None:
        super().__init__()
        self.wrapper = operator

    def forward(self, codes: Tensor, noise: Tensor, origins: Tensor) -> Tensor:
        """Raw Ay [B,48,h,w], aligned noise [B,48,s,s] and [B,2] offsets to [B,48,s,s]."""
        return enlarge(self.wrapper, codes, noise, origins)


class Detail(nn.Module):
    """Rate unobserved detail with the discriminators trained on supervised natural crops."""

    def __init__(self, perceptual: nn.Module, heads: nn.Module, rate: Tensor) -> None:
        """The scalar CUDA rate follows the adversarial ramp on the supervised tasks."""
        super().__init__()
        self.vgg = perceptual
        self.heads = heads
        self.rate = rate

    def forward(self, image: Tensor) -> Tensor:
        """Return a scalar soft margin on the full-resolution signed RGB [B,3,512,512] prediction."""
        hidden = self.vgg.scaling_layer(image)
        result = hidden.new_zeros((), dtype=torch.float32)
        self.heads.requires_grad_(False)
        for i in range(4):
            hidden = getattr(self.vgg.net, f"slice{i + 1}")(hidden)
            if i:
                normalized = _normalize_tensor(hidden) * hidden.shape[1] ** 0.5
                logit = self.heads[i - 1](normalized).float()
                result = result + functional.softplus(-logit).mean() / 3
        self.heads.requires_grad_(True)
        return self.rate * result


class Privileged(Horizon):
    """Distill the clean-path prediction with identical stochastic detail at the same pixel locations."""

    def __init__(self, plan: Plan) -> None:
        super().__init__(plan)
        self.cropped = Cropped(self.upscaler)
        self.reference = {"wrapper." + key: value for key, value in self.teacher.items()}
        self.weight = self.options.get("teacher_loss", 0.0)
        self.fixed_teacher = None
        if size := self.options.get("teacher_size"):
            from routes import initial_upscaler

            self.fixed_teacher = Upscale(initial_upscaler(size))
            self.fixed["privileged"] = self.fixed_teacher.model
        if weight := self.options.get("detail_reward"):
            if self.quality is not None or self.options["critic"] != "features":
                raise ValueError("Select one detail objective and the VGG critics")
            self.options["quality"] = weight
            base = self.distribution.base
            self.quality = Detail(base.perceptual, base.critic, self.adversarial)

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Supervise raw [B,48,crop/8,crop/8] against a stronger clean path on the matching scene."""
        if not isinstance(batch, Lesson):
            return super().render(batch)
        size = batch.size
        source = self.source(batch)
        if size.mode == "recursive":
            middle = self.noise(size.batch, 48, size.side // 16)
            with torch.set_grad_enabled(self.options.get("unroll", False)):
                source = self.upscaler(source, middle)
            if self.options.get("restore_opaque", False):
                source = self.ay.complete(source[:, :32])
        noise = self.noise(size.batch, 48, size.crop // 8)
        args = batch.teacher.codes.float(), noise, batch.origins
        with torch.no_grad():
            if self.fixed_teacher is not None:
                target = enlarge(self.fixed_teacher, *args)
            else:
                target = torch.func.functional_call(self.cropped, self.reference, args, strict=True)
        output = enlarge(self.upscaler, source, noise, batch.origins)
        scale = self.upscaler.stats["scale"]
        difference = ((output - target) / scale)[:, :32]
        distance = (
            difference.square().mean()
            if self.options.get("teacher_l2")
            else difference.abs().mean()
        )
        return output, self.weight * distance


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Privileged, Aligned)
