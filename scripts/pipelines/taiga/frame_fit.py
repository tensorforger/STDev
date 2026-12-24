"""Predict per-channel gain and bias for transferred latent bases before RGB training."""

import numpy as np
import torch
from direct_transfer import batches, match_affine
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.taiga.bridge import Bridge, frame_statistics
from stdev.pipelines.taiga.transport import Transport


def targets(model: Bridge | Transport, donor: Bridge | Transport, x: Tensor, y: Tensor) -> Tensor:
    """Regress a global bias and centered affine fit for each stride-8 channel.

    args:
        x, y: [B,C,H/s,W/s] and [B,D,H/t,W/t] aligned posterior means of training images
    returns:
        gain, bias and bias-only targets concatenated as a [B,96] array
    """
    new, old = [
        functional.pixel_shuffle(m.align(a), m.stride // 8) for m, a in ((model, x), (donor, y))
    ]
    a, b = new.mean((2, 3)), old.mean((2, 3))
    z = new - a[:, :, None, None]
    gain = (z * (old - b[:, :, None, None])).mean((2, 3)) / (z.square().mean((2, 3)) + 1e-4)
    return torch.cat([gain - 1, b - a * gain, b - a], 1)


def calibration(features: Tensor, desired: Tensor) -> nn.Linear:
    """Fit one linear map from [N,C] features to [N,96] corrections, centering on training rows."""
    scale = features.std(0, correction=0).clamp_min(1e-6)
    projection = nn.Linear(features.shape[1], desired.shape[1])
    projection.weight.zero_()
    projection.bias.zero_()
    match_affine(projection, features / scale, desired, 0.1)
    projection.weight.div_(scale)
    return projection.eval().requires_grad_(False)


@torch.no_grad()
def fit_frame_affine(
    model: Bridge,
    parent: Bridge,
    native: np.ndarray,
    donor: np.ndarray,
    count: int,
) -> dict:
    """Add a trainable correction fitted on aligned [N,C,H/s,W/s] and [N,D,H/t,W/t] arrays."""
    if count < 2 or count > min(len(native), len(donor)) or model.frame_affine is not None:
        raise ValueError("Fit an uncorrected projection on two or more paired frames")
    pairs = [
        (frame_statistics(x), targets(model, parent, x, y))
        for x, y in batches(native, donor, 0, count, torch.device("cpu"))
    ]
    features, desired = [torch.cat(block) for block in zip(*pairs, strict=True)]
    projection = calibration(features, desired[:, :64])
    model.frame_affine = projection.requires_grad_(True).train(model.training)
    return dict(frame_affine=True, descriptor="mean_std_detail_rms", frame_ridge=0.1)
