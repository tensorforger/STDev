"""Use independent draws to reduce the reconstruction penalty on conditional texture diversity."""

from typing import TYPE_CHECKING

import torch
from bounded_v1 import BoundedMixture
from jitter_v1 import Jitter, JitterUpdate, phase_error, shift_rgb
from multiscale_v1 import FrameBatch, unpack_frame
from multitrain_v1 import train as multiscale_train
from reconstruction_v2 import TAGS
from torch import Tensor, nn
from torchmetrics.functional.image.lpips import _normalize_tensor

if TYPE_CHECKING:
    from interface import Plan

MEASUREMENTS = (*TAGS[:3], "within_rgb", "within_vgg", *TAGS[5:])


def half_distance(one_sided: Tensor) -> Tensor:
    """Half the scalar distance in value with the full one-sided derivative for a random ordered pair."""
    return one_sided - 0.5 * one_sided.detach()


class TwoDraws(nn.Module):
    """Retain the ordinary VGG and RGB losses, subtracting half the average within-model distance."""

    def __init__(self, original: Jitter, plan: "Plan") -> None:
        super().__init__()
        self.shifted = original
        self.alternate: Tensor | None = None
        self.outputs: list[Tensor] = []
        rgb = plan.options.get("rgb_spread", 1.0)
        vgg = plan.options.get("vgg_spread", 0.7)
        if not 0 <= rgb <= 1 or not 0 <= vgg <= 1:
            raise ValueError("Use coefficients in [0,1]")
        if original.band or original.quantile or original.original.kind != "features":
            raise ValueError("Use feature critics without other distribution terms")
        self.band = -rgb * plan.options.get("pixel", 1.0)
        self.quantile = -vgg * plan.perceptual
        if self.quantile:
            for i in range(1, 6):
                getattr(original.original.perceptual.net, f"slice{i}").register_forward_hook(
                    self.capture
                )

    @property
    def active(self) -> Tensor:
        """Scalar flag for shared jitter, zero during graph validation."""
        return self.shifted.active

    def capture(self, module: nn.Module, inputs: tuple[Tensor, ...], result: Tensor) -> None:
        """Save one VGG activation [B,C,h,w] in order of invocation."""
        self.outputs.append(result)

    def difference(self, alternative: Tensor) -> Tensor:
        """Signed independent sample [B,3,H,W] to the scalar distance between normalized VGG features."""
        if not self.quantile:
            return alternative.new_zeros(())
        net = self.shifted.original.perceptual
        if len(self.outputs) != 10:
            raise ValueError("Expected one prediction and one ground truth for each VGG layer")
        hidden = net.scaling_layer(alternative)
        total = alternative.new_zeros(())
        for i in range(5):
            hidden = getattr(net.net, f"slice{i + 1}")(hidden)
            diff = _normalize_tensor(self.outputs[2 * i]) - _normalize_tensor(hidden)
            total = total + net.lins[i](diff.square()).float().mean()
        self.outputs.clear()
        return total

    def forward(
        self, result: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Paired signed RGB [B,3,H,W] and the detached second draw to five scalar losses."""
        other = self.alternate
        self.alternate = None
        if other is None or other.requires_grad:
            raise ValueError("Missing detached comparison draw")
        pixel_separation = (result - other).abs().mean()
        penalty = 0.0
        if self.shifted.penalty:
            penalty = self.shifted.penalty * phase_error(result, image, self.shifted.period)
        span = self.shifted.span
        if span:
            shift = (
                torch.randint(span, (len(image), 2), device=image.device) - span // 2
            ) * self.active
            result = shift_rgb(result, shift)
            image = shift_rgb(image, shift)
            other = shift_rgb(other, shift)
        feature, generator, hinge, _, _ = self.shifted.original(result, image)
        separation = self.difference(other)
        return (
            feature + penalty,
            generator,
            hinge,
            half_distance(pixel_separation),
            half_distance(separation),
        )


class EnergyUpdate(JitterUpdate):
    """Backpropagate through one draw per update while both draws use the same current weights."""

    def __init__(self, plan: "Plan") -> None:
        super().__init__(plan)
        if getattr(self.model, "noise", 0.0) <= 0:
            raise ValueError("Use a stochastic decoder")
        self.objective = TwoDraws(self.objective, plan)

    def step(self, batch: FrameBatch) -> Tensor:
        """Byte RGB and clean FP16 native means to ten scalar values including both within-model distances."""
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            _, codes, frame, origins = unpack_frame(batch)
            self.objective.alternate = self.model.decode_crop(codes, frame, origins).float()
        return super().step(batch)


def train(plan: "Plan", smoke: bool) -> None:
    multiscale_train(plan, smoke, operation=EnergyUpdate, dataset=BoundedMixture, tags=MEASUREMENTS)
