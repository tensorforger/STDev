"""Shared-context rendering for the first family of Taiga pyramid models."""

import torch
from pyramid_v1 import Pyramid
from torch import Tensor

from stdev.pipelines.taiga.tiles import Footprint, tiled_rgb


def decode(
    model: Pyramid, codes: Tensor, core: int = 512, destination: torch.device | str | None = None
) -> Tensor:
    """FP32 clean means [B,24,h,w] or [B,32,h,w] to unclamped RGB [B,3,H,W] at stride 16 or 8."""
    inputs = codes.to(dtype=next(model.parameters()).dtype, memory_format=torch.channels_last)
    if model.stride == 8 and any(dimension % 2 for dimension in inputs.shape[-2:]):
        raise ValueError("FLUX.2 requires even latent sizes")
    if core == 0:
        result = model(inputs).float() * 0.5 + 0.5
        return result if destination is None else result.to(destination)
    context = model.context(inputs)
    footprint = Footprint.pyramid(model.stride, model.kind, model.depth)

    def predict(region: Tensor, top: int, left: int) -> Tensor:
        """[B,C,h,w] aligned local codes to unit RGB [B,3,H,W] with global context."""
        return (
            model.local(region.contiguous(memory_format=torch.channels_last), context).float() * 0.5
            + 0.5
        )

    return tiled_rgb(inputs, predict, footprint, core, destination)
