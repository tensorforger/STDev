"""Refit residual branch gains after removing velocity blocks, without changing inference cost."""

import math

import torch
from torch import Tensor

from stdev.pipelines.taiga.depth import Sample
from stdev.pipelines.taiga.transport import Transport


def apply_gains(state: dict[str, Tensor], gains: list[list[float]]) -> dict[str, Tensor]:
    """Fold attention and feed-forward gains into the original adaptive normalization projections.

    args:
        state: retained model weights, including [6*D,K] and [6*D] modulation projections
        gains: one positive pair of scalars for each retained block, in order
    returns:
        adjusted state dict with the same keys, shapes and dtypes. Unchanged tensors are shared.
    """
    prefix = "predictor.blocks."
    keys = {int(key.split(".")[2]) for key in state if key.startswith(prefix)}
    if not gains or keys != set(range(len(gains))):
        raise ValueError("Provide a gain pair for each retained block")
    result = state.copy()
    for index, pair in enumerate(gains):
        if len(pair) != 2 or not all(0 < g < math.inf for g in pair):
            raise ValueError(pair)
        for field in ("weight", "bias"):
            name = f"{prefix}{index}.modulation.1.{field}"
            value = state[name].clone()
            parts = value.unflatten(0, (6, -1))
            for group, gain in zip((2, 5), pair, strict=True):
                parts[group].mul_(gain)
            result[name] = value
    return result


def fit_gains(
    model: Transport, batches: list[Sample], steps: int, rate: float = 0.025
) -> list[list[float]]:
    """Fit two multipliers per retained block against an intact decoder's final prediction.

    args:
        model: frozen, already shortened flow
        batches: fixed training crops with [B,32,h,w] base, noise and intact target
            plus their [B,D,h,w] context. Each noise draw is paired with its teacher.
        steps: Adam steps over the calibration set
        rate: initial gain learning rate
    returns:
        per-block attention and feed-forward gains, to apply once to FP32 weights
    """
    if (
        not batches
        or steps < 1
        or not 0 < rate <= 0.25
        or model.training
        or any(p.requires_grad for p in model.parameters())
    ):
        raise ValueError("Use a frozen flow, matched samples and positive step count")
    blocks = model.predictor.blocks
    gains = torch.ones(
        len(blocks), 2, device=model.std.device, dtype=torch.float32, requires_grad=True
    )
    optimizer = torch.optim.Adam([gains], lr=rate)
    scale = (model.scale.float() * model.std.float()).clamp_min(1e-8)
    handles = []

    def adjust(index: int, output: Tensor) -> Tensor:
        """Scale only the two residual gates in [B,6*D] modulation parameters."""
        values = output.unflatten(-1, (2, 3, -1))
        fixed = values[:, :, :2]
        gates = values[:, :, 2:3].float() * gains[index][None, :, None, None]
        return torch.cat((fixed, gates.to(output.dtype)), 2).flatten(1)

    try:
        with torch.enable_grad():
            for index, block in enumerate(blocks):
                handles.append(
                    block.modulation.register_forward_hook(
                        lambda module, inputs, output, index=index: adjust(index, output)
                    )
                )
            for step in range(steps):
                item = batches[step % len(batches)]
                optimizer.param_groups[0]["lr"] = (
                    rate * 0.5 * (1 + math.cos(math.pi * step / steps))
                )
                optimizer.zero_grad(set_to_none=True)
                actual = model.sample(item.base, item.shared, item.noise)
                loss = ((actual - item.target) / scale).square().mean() + 0.005 * (
                    gains - 1
                ).square().mean()
                loss.backward()
                if gains.grad is None or not torch.isfinite(gains.grad).all():
                    raise FloatingPointError("Invalid gain gradient")
                optimizer.step()
                with torch.no_grad():
                    gains.clamp_(0.5, 1.75)
    finally:
        for handle in handles:
            handle.remove()
    return gains.detach().cpu().tolist()
