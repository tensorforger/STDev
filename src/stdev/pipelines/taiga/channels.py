"""Remove preview channels using the error of the next 3×3 convolution on training images."""

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from stdev.pipelines.taiga.direct import Direct, ShortResidual


@dataclass(frozen=True)
class ProjectionFit:
    """Surviving input indices [D], FP32 kernel [K,D,3,3], bias [K] and regularized squared error."""

    channels: Tensor
    weight: Tensor
    bias: Tensor
    error: float


def layers(model: Direct, stage: str, index: int = 0) -> tuple[str, str]:
    """Pair output and input dimensions across a subpixel shuffle and local activation."""
    if model.kind != "preview" or model.field is not None:
        raise ValueError("Select a Low preview")
    if stage == "branch":
        if not 0 <= index < len(model.coarse) or not isinstance(model.coarse[index], ShortResidual):
            raise ValueError("Use a short residual block from the stride-eight trunk")
        prefix = f"coarse.{index}.branch"
        return prefix + ".0", prefix + ".2"
    if index:
        raise ValueError(index)
    if stage == "width" and not len(model.coarse) and isinstance(model.trunk, nn.SiLU):
        if model.native is not None:
            raise ValueError("The parallel native projection also uses this channel dimension")
        return "stem.0", "head.0" if model.packed else "upsample.0"
    if stage == "middle" and not model.packed and not len(model.detail):
        return "upsample.0", "head.0" if model.direct else "upsample.3"
    if stage == "fine" and not (model.packed or model.direct or len(model.fine_blocks)):
        return "upsample.3", "upsample.6"
    raise ValueError(f"The {stage} stage is absent or has additional residual connections")


def features(model: Direct, stage: str, frame: Tensor, crop: Tensor, index: int = 0) -> Tensor:
    """Full and cropped normalized means [B,C,h,w] to the input [B,D,H,W] of a 3×3 convolution."""
    layers(model, stage, index)
    if stage == "branch":
        hidden = model.project(crop, model.context(frame))
        for i in range(index):
            hidden = model.coarse[i](hidden)
        branch = model.coarse[index].branch
        return branch[1](branch[0](hidden))
    hidden = model.features(crop, model.context(frame))[0]
    if stage == "width":
        return hidden
    middle = model.detail(model.upsample[:3](hidden))
    if stage == "middle":
        return middle
    return model.upsample[3:6](middle)


def second_moment(values: Tensor) -> Tensor:
    """[B,D,H,W] features to FP64 sums [9D+1,9D+1] for convolutional neighborhoods with bias."""
    stride = max(3, (min(values.shape[2:]) // 12) | 1)
    neighborhoods = functional.unfold(values, 3, padding=1, stride=stride)
    inputs = torch.cat([neighborhoods, torch.ones_like(neighborhoods[:, :1])], dim=1)
    flattened = inputs.transpose(1, 2).flatten(0, 1).double()
    return flattened.T @ flattened


def penalty(moment: Tensor, ridge: float) -> Tensor:
    """Convert [9D+1,9D+1] joint sums to regularized means, keeping the intercept unpenalized."""
    if moment.ndim != 2 or moment.shape[0] != moment.shape[1] or (moment.shape[0] - 1) % 9:
        raise ValueError(moment.shape)
    if not torch.isfinite(moment).all() or moment[-1, -1] <= 0 or not ridge > 0:
        raise ValueError("Use finite nonempty moments and positive ridge")
    regularized = moment.double() / moment[-1, -1]
    regularized.diagonal()[:-1].add_(ridge)
    return regularized


@torch.no_grad()
def select(
    layer: nn.Conv2d, moment: Tensor, widths: Iterable[int], ridge: float = 1e-5
) -> dict[int, ProjectionFit]:
    """Eliminate one group of nine kernel inputs at a time.

    args:
        layer: channel-mixing 3×3 projection on D inputs, with bias
        moment: [9D+1,9D+1] joint sums from training activations and an intercept
        widths: desired numbers of surviving channels
        ridge: penalty on squared change from the trained kernel
    returns:
        fits indexed by width, each using a nested subset of original channels
    """
    wanted = set(widths)
    width = layer.in_channels
    if not wanted or min(wanted) < 1 or max(wanted) >= width or layer.groups != 1:
        raise ValueError((width, wanted))
    if layer.kernel_size != (3, 3) or layer.bias is None or moment.shape != (9 * width + 1,) * 2:
        raise ValueError((layer, moment.shape))
    parameters = torch.cat([layer.weight.flatten(1), layer.bias[:, None]], dim=1)
    fitted = parameters.T.to(moment.device, torch.float64).contiguous()
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(penalty(moment, ridge)))
    channels = torch.arange(width, device=moment.device)
    error = 0.0
    fits = {}
    # [D,9], [D,9,9], [D,9,K]
    while len(channels) > min(wanted):
        groups = torch.arange(len(channels) * 9, device=moment.device).reshape(-1, 9)
        diagonal = inverse[groups[:, :, None], groups[:, None, :]]
        weights = fitted[:-1].reshape(len(channels), 9, -1)
        scaled = torch.linalg.solve(diagonal, weights)
        loss = (weights * scaled).sum((1, 2))
        remove = int(loss.argmin())
        error += float(loss[remove])
        keep = torch.arange(len(channels), device=moment.device) != remove
        remaining = torch.cat([groups[keep].flatten(), groups.new_tensor([len(fitted) - 1])])
        crossing = inverse.index_select(1, groups[remove]).index_select(0, remaining)
        fitted = fitted.index_select(0, remaining) - crossing @ scaled[remove]
        channels = channels[keep]
        if len(channels) in wanted:
            kernel = fitted[:-1].T.reshape(layer.out_channels, len(channels), 3, 3)
            fits[len(channels)] = ProjectionFit(
                channels.clone(),
                kernel.float().contiguous(),
                fitted[-1].float().contiguous(),
                error,
            )
        if len(channels) > min(wanted):
            restricted = inverse.index_select(0, remaining).index_select(1, remaining)
            inverse = restricted - crossing @ torch.linalg.solve(diagonal[remove], crossing.T)
    return fits


def narrowed(
    model: Direct,
    stage: str,
    fit: ProjectionFit,
    index: int = 0,
    state: dict[str, Tensor] | None = None,
) -> dict[str, Tensor]:
    """Produce a frozen state dictionary with the two changed kernels and any associated biases."""
    before, after = layers(model, stage, index)
    if state is None:
        state = model.state_dict()
    width = model.get_submodule(after).in_channels
    factor = model.get_submodule(before).out_channels // width
    inputs = fit.channels.to(state[before + ".weight"].device)
    if not torch.equal(inputs, torch.unique(inputs, sorted=True)) or len(inputs) >= width:
        raise ValueError("Invalid surviving channels")
    outputs = (factor * inputs[:, None] + torch.arange(factor, device=inputs.device)).flatten()
    for part in ("weight", "bias"):
        state[before + "." + part] = state[before + "." + part].index_select(0, outputs)
        if stage == "width":
            name = "context.project.2." + part
            state[name] = state[name].index_select(0, torch.cat([inputs, inputs + width]))
        name = after + "." + part
        state[name] = getattr(fit, part).to(state[name])
    return state
