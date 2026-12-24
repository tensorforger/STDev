"""Fit both input maps of a direct Taiga decoder on paired native training means."""

import hashlib
from collections.abc import Iterator

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.taiga.alignment import ContextAlignment
from stdev.pipelines.taiga.direct import Direct


def batches(
    native: np.ndarray,
    donor: np.ndarray,
    start: int,
    end: int,
    device: torch.device,
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield FP32 [B,C,H/s,W/s] and [B,D,H/t,W/t] normalized means for the same training frames."""
    for first in range(start, end, 4):
        last = min(end, first + 4)
        yield tuple(
            torch.tensor(a[first:last], device=device, dtype=torch.float32) for a in (native, donor)
        )


def select(values: Tensor, stride: int) -> Tensor:
    """NCHW [B,C,h,w] features to [N,C] using a regular lattice on every image."""
    return values[:, :, ::stride, ::stride].movedim(1, -1).flatten(0, 2)


def install(layer: nn.Conv2d, fit: ContextAlignment) -> Tensor:
    """Copy fitted parameters and return the [D] FP32 mean of the fit targets."""
    weight, bias, mean = fit.solve()
    layer.weight.copy_(weight)
    layer.bias.copy_(bias)
    return mean


def errors(actual: Tensor, target: Tensor, mean: Tensor) -> Tensor:
    """Squared sums and count for predictions [B,D,h,w] and training mean [D]."""
    error = (actual - target).square().sum(dtype=torch.float64)
    variance = (target - mean.reshape(1, -1, 1, 1)).square().sum(dtype=torch.float64)
    return torch.stack([error, variance, actual.new_tensor(actual.numel(), dtype=torch.float64)])


def affine_targets(
    child: Direct, parent: Direct, x: Tensor, y: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Match the teacher's post-affine features using only paired training means.

    args:
        x: normalized [B,C,H/s,W/s] child means
        y: normalized [B,D,H/t,W/t] teacher means
    returns:
        hidden: [B,K] last descriptor features
        difference: [B,2W] correction to the existing gain and bias for W channels
        offset: [B,2W] correction holding the gain fixed
    """
    pooled = child.context.reduce(x).mean((2, 3))
    hidden = child.context.project[:2](pooled)
    current_gain, current_bias = child.context.project[2](hidden).chunk(2, 1)
    source = child.stem(x)
    target = parent.project(y, parent.context(y))
    source_mean = source.mean((2, 3))
    target_mean = target.mean((2, 3))
    centered = source - source_mean[:, :, None, None]
    covariance = (centered * (target - target_mean[:, :, None, None])).mean((2, 3))
    gain = covariance / (centered.square().mean((2, 3)) + 1e-6)
    bias = target_mean - source_mean * gain
    difference = torch.cat([gain - current_gain - 1, bias - current_bias], 1)
    fixed = target_mean - source_mean * (1 + current_gain) - current_bias
    return hidden, difference, torch.cat([torch.zeros_like(fixed), fixed], 1)


def match_affine(
    layer: nn.Linear, features: Tensor, difference: Tensor, ridge: float = 0.02
) -> None:
    """Predict [N,2W] gain and bias adjustments from [N,K] hidden features of the same frames."""
    x = features.double()
    y = difference.double()
    centered = x - x.mean(0)
    gram = centered.T @ centered
    penalty = ridge * gram.diagonal().mean().clamp_min(1.0e-8)
    gram.diagonal().add_(penalty)
    weight = torch.linalg.solve(gram, centered.T @ (y - y.mean(0))).T
    bias = y.mean(0) - weight @ x.mean(0)
    if not (torch.isfinite(weight).all() and torch.isfinite(bias).all()):
        raise ValueError("Nonfinite descriptor adjustment")
    layer.weight.add_(weight.float())
    layer.bias.add_(bias.float())


@torch.no_grad()
def fit_direct(
    child: Direct,
    parent: Direct,
    native: np.ndarray,
    donor: np.ndarray,
    count: int,
    check: int,
    device: torch.device,
    match_features: bool = False,
) -> dict:
    """Refit the stem and pooled descriptor, keeping all RGB synthesis weights.

    args:
        native: [N,C,H/s,W/s] clean normalized codes of the new encoder
        donor: [N,D,H/t,W/t] clean normalized codes from the same images in the same order
        count, check: sizes of disjoint fitting and diagnostic slices
    returns:
        fit identity and diagnostic errors before any RGB tuning
    """
    if any(model.native is not None or model.field is not None for model in (child, parent)):
        raise ValueError("Use a direct decoder with a single stem and a pooled descriptor")
    if match_features and child.kind != "preview":
        raise ValueError("Feature matching requires a Low preview")
    height, width = (v * child.stride for v in native.shape[-2:])
    if (
        min(count, check) < 1
        or any(v < 16 or v % 16 for v in (height, width))
        or min(len(native), len(donor)) < count + check
        or native.dtype.kind != "f"
        or donor.dtype.kind != "f"
        or native.shape[1] != child.stem[0].in_channels
        or donor.shape[1:]
        != (parent.stem[0].in_channels, height // parent.stride, width // parent.stride)
    ):
        raise ValueError((native.shape, donor.shape, count, check))
    state = child.state_dict()
    for name, value in parent.state_dict().items():
        if not name.startswith(("stem.0.", "context.reduce.1.")):
            state[name] = value
    child.load_state_dict(state, strict=True)
    parent.to(device)
    child.to(device)
    layer = child.stem[0]
    reduction = child.context.reduce[1]
    stem = ContextAlignment(layer.in_channels, layer.out_channels, device, layer.kernel_size[0])
    context = ContextAlignment(reduction.in_channels, reduction.out_channels, device, 1)
    digest = hashlib.sha256()
    for a in (native, donor):
        for first in range(0, count, 4):
            digest.update(np.ascontiguousarray(a[first : min(first + 4, count)]))
    scale = child.stride // 8
    for x, y in batches(native, donor, 0, count, device):
        target = functional.pixel_unshuffle(parent.stem(y), scale)
        stem.add(x, select(target, 3), 3)
        packed = child.context.reduce[0](x)
        features = parent.context.reduce[:2](y)
        context.add(packed, select(features, 1), 1)
    center = install(layer, stem)
    average = install(reduction, context)
    shift = torch.zeros_like(average, dtype=torch.float64)
    for x, y in batches(native, donor, 0, count, device):
        before = parent.context.reduce(y)
        after = child.context.reduce(x)
        shift += (before - after).mean((2, 3), dtype=torch.float64).sum(0)
    offset = child.context.project[0]
    offset.bias.add_(offset.weight @ (shift / count).float())
    if match_features:
        rows = [
            affine_targets(child, parent, x, y) for x, y in batches(native, donor, 0, count, device)
        ]
        features, difference, _ = zip(*rows, strict=True)
        match_affine(child.context.project[2], torch.cat(features), torch.cat(difference))
    moments = torch.zeros((2, 3), dtype=torch.float64, device=device)
    description = torch.zeros(2, dtype=torch.float64, device=device)
    for x, y in batches(native, donor, count, count + check, device):
        target = functional.pixel_unshuffle(parent.stem(y), scale)
        moments[0] += errors(layer(x), target, center)
        moments[1] += errors(child.context.reduce[:2](x), parent.context.reduce[:2](y), average)
        expected = parent.context(y)
        deviation = child.context(x) - expected
        description[0] += deviation.square().sum(dtype=torch.float64)
        description[1] += expected.numel()
    if (
        not torch.isfinite(moments).all()
        or (moments[:, 1:] <= 0).any()
        or not torch.isfinite(description).all()
    ):
        raise ValueError("Invalid direct decoder transfer diagnostics")
    report = dict(
        donor=parent.source,
        channels=layer.in_channels,
        stride=child.stride,
        kernel=layer.kernel_size[0],
        fit_count=count,
        check_count=check,
        fit_sha256=digest.hexdigest(),
        descriptor_rmse=float((description[0] / description[1]).sqrt()),
    )
    for key, row in zip(("stem", "context"), moments, strict=True):
        report[key + "_r2"] = float(1 - row[0] / row[1])
        report[key + "_rmse"] = float((row[0] / row[2]).sqrt())
    if match_features:
        report["match_features"] = True
    child.cpu()
    return report
