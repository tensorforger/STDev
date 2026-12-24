"""Send clean native means directly to every spatial modulation layer of the High RGB readout."""

from typing import TYPE_CHECKING

import torch
from multiscale_v1 import crop_spatial
from torch import Tensor
from transport_v2 import Trainable, decode, renderer

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "initialize", "renderer"]


class WithNative(Trainable):
    """Use the same whole-frame coordinates for the local native crop and the sampled readout."""

    def decode_crop(self, codes: Tensor, frame: Tensor, origins: Tensor) -> Tensor:
        """Clean local/full NCHW means and [B,2] origins to signed [B,3,H,W] RGB."""
        height, width = (size * self.stride // 16 for size in codes.shape[-2:])
        grid = crop_spatial(self.context(frame), origins, height, width, 16)
        shared = self.guidance(grid)
        base = crop_spatial(self.base(frame), origins, height * 2, width * 2, 8)
        noise = torch.randn(base.shape, device=base.device, dtype=torch.float32) * self.temperature
        raw = self.sample(base, shared, noise, gradient_calls=self.gradient_calls)
        return self.rgb(self.readout_inputs(codes, raw))


def build(plan: "Plan", initialize: bool) -> WithNative:
    if not plan.network.get("native_skip") or initialize and plan.initial is None:
        raise ValueError("Supply a High parent and use native_skip=True")
    model = WithNative(
        plan.source, gradient_calls=plan.options.get("gradient_calls", 1), **plan.network
    )
    if initialize:
        if plan.trainer not in ("distribution_v1", "token_v1", "guided_v1"):
            raise ValueError("Use an RGB objective")
        model.align.requires_grad_(False)
        model.predictor.requires_grad_(model.gradient_calls > 0)
        model.predictor.conditioning.hff_projection.requires_grad_(False)
    return model


@torch.no_grad()
def initialize(model: WithNative, weights: dict[str, Tensor], plan: "Plan") -> None:
    """Restore the parent kernels [D,32,k,k] and set all new RGB input columns to zero."""
    values = weights.copy()
    for key, current in model.state_dict().items():
        parent = weights[key]
        if parent.shape == current.shape:
            continue
        if not key.startswith("rgb.") or not key.endswith(
            ("conv_in.weight", "conv_y.weight", "conv_b.weight")
        ):
            raise ValueError((key, parent.shape, current.shape))
        if parent.shape[1] != 32 or current.shape[1] != 32 + model.align.in_channels:
            raise ValueError((plan.name, key))
        expanded = torch.zeros_like(current)
        expanded[:, :32].copy_(parent)
        values[key] = expanded
    model.load_state_dict(values, strict=True)
