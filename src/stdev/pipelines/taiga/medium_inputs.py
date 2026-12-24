"""Warm-start a WiT readout after reducing the depth of a stochastic predictor."""

import torch
from torch import Tensor
from torch.nn import functional

from stdev.pipelines.taiga.depth import Sample
from stdev.pipelines.taiga.transport import Transport


def concatenate(prediction: Tensor, native: Tensor | None) -> Tensor:
    """Concatenate sampled Ay [B,32,H/8,W/8] and optional normalized [B,C,H/s,W/s] means."""
    if prediction.ndim != 4 or prediction.shape[1] != 32:
        raise ValueError("Expected sampled Ay RGB means")
    if native is None:
        return prediction
    if native.shape[-2:] != prediction.shape[-2:]:
        if tuple(2 * d for d in native.shape[-2:]) != prediction.shape[-2:]:
            raise ValueError("Native stride must be 8 or 16")
        native = functional.interpolate(native, scale_factor=2, mode="nearest")
    return torch.cat((prediction, native.to(prediction)), 1)


def fit_projection(
    prediction: Tensor, target: Tensor, native: Tensor | None, ridge: float = 0.001
) -> Tensor:
    """Map the two input sources to the old readout coordinates with an identity prior.

    args:
        prediction,target: [B,32,h,w] crop predictions from shortened and intact networks
        native: optional normalized [B,C,h,w] or [B,C,h/2,w/2] corresponding native means
        ridge: positive regularization in units of the individual input variance
    returns:
        coefficients: FP32 [32,32+C+1] mapping including a constant offset
    """
    if prediction.shape != target.shape or not 0 < ridge < 1:
        raise ValueError("Use matching target and prediction shapes with positive ridge")
    source = (
        concatenate(prediction, native)
        .movedim(1, -1)
        .reshape(-1, 32 + (native.shape[1] if native is not None else 0))
        .double()
    )
    delta = (target.double() - prediction.double()).movedim(1, -1).reshape(-1, 32)
    means = source.mean(0, keepdim=True)
    design = source - means
    differences = delta.mean(0, keepdim=True)
    gram = design.T @ design
    gram.diagonal().add_(gram.diagonal().clamp_min(1e-9) * ridge)
    weights = torch.linalg.solve(gram, design.T @ (delta - differences))
    offset = differences - means @ weights
    weights.diagonal().add_(1)
    return torch.cat((weights, offset), 0).T.contiguous().float()


def fold(state: dict[str, Tensor], coefficients: Tensor) -> dict[str, Tensor]:
    """Compose a [32,32+C+1] affine map with both saved WiT [D,32,1,1] projections."""
    if (
        coefficients.ndim != 2
        or coefficients.shape[0] != 32
        or coefficients.shape[1] < 33
        or not coefficients.isfinite().all()
    ):
        raise ValueError("Invalid affine map")
    updated = state.copy()
    for key in ("rgb.0", "rgb.condition"):
        weight = state[key + ".weight"]
        bias = state[key + ".bias"]
        if weight.shape[1:] != (32, 1, 1):
            raise ValueError("Apply before extending WiT input channels")
        fused = weight.flatten(1).double() @ coefficients.to(
            device=weight.device, dtype=torch.float64
        )
        updated[key + ".weight"] = fused[:, :-1, None, None].contiguous().to(weight.dtype)
        updated[key + ".bias"] = (bias.double() + fused[:, -1]).to(bias.dtype)
    return updated


@torch.no_grad()
def recalibrate(model: Transport, batches: list[Sample], frames: Tensor, combined: bool) -> Tensor:
    """Regress from shortened rollout to intact coordinates on the same normalized training means.

    args:
        model: shortened predictor with its fitted branch gains, original RGB renderer
        batches: calibration samples with matched noise and the teacher's final [B,32,h,w] code
        frames: normalized [N,C,H/s,W/s] full means in calibration order
        combined: include the clean native inputs in addition to the sampled code
    returns:
        FP32 [32,32+C+1] affine map on CPU. C is zero if native inputs are omitted.
    """
    if model.readout != "medium" or model.native_skip or model.training or not batches:
        raise ValueError("Choose a frozen WiT readout without a previous native skip")
    prediction = torch.cat([model.sample(item.base, item.shared, item.noise) for item in batches])
    target = torch.cat([item.target for item in batches])
    if frames.shape[0] != len(prediction):
        raise ValueError("Expected one native frame per example")
    local = None
    if combined:
        scale = model.stride
        span = 8 * prediction.shape[2]
        y, x = [(length * scale - span) // 128 * 64 // scale for length in frames.shape[-2:]]
        local = frames[:, :, y : y + span // scale, x : x + span // scale].to(
            device=prediction.device, dtype=model.align.weight.dtype
        )
    return fit_projection(prediction, target, local).cpu()
