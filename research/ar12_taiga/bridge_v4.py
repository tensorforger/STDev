"""Use a single learned per-image affine correction when reusing one-call decoders."""

from typing import TYPE_CHECKING

import torch
from bridge_v1 import Adapted, decode, renderer
from multiscale_v1 import crop_spatial
from torch import Tensor
from transport_v7 import load_transfer

if TYPE_CHECKING:
    from interface import Plan

__all__ = ["build", "decode", "renderer"]


class Corrected(Adapted):
    """Align the base of every crop using the same full-frame statistics."""

    def decode_crop(self, codes: Tensor, frame: Tensor, origins: Tensor) -> Tensor:
        """Local and full NCHW normalized means and [B,2] pixel offsets to unclamped signed RGB."""
        if self.frame_affine is None:
            return super().decode_crop(codes, frame, origins)
        grid = self.condition(frame)
        height, width = (size * self.stride // 16 for size in codes.shape[-2:])
        region = crop_spatial(grid, origins, height, width, 16)
        raw = self.project(codes, region, self.noise_for(codes), frame=frame)
        return self.rgb(raw.contiguous(memory_format=torch.channels_last))


def build(plan: "Plan", initialize: bool) -> Corrected:
    """Retain the calibrated gain and bias as trainable parameters."""
    if (
        plan.initial is not None
        or plan.effort != "medium"
        or plan.options.get("margin", 0)
        or not plan.network.get("frame_affine")
    ):
        raise ValueError("Use a calibrated fixed-time initialization without an extra border")
    model = Corrected(plan.source, **plan.network)
    if initialize:
        load_transfer(model, plan)
    return model
