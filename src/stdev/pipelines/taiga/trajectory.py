"""Fit the final velocity projection of a shortened flow on matched trajectories."""

import math

import torch
from torch import Tensor

from stdev.pipelines.flux2.model import shift_sigmas
from stdev.pipelines.taiga.depth import Sample, distance
from stdev.pipelines.taiga.transport import Transport


def factors(model: Transport) -> Tensor:
    """Return FP32 [calls] coefficients of the velocities in the final normalized residual update."""
    times = shift_sigmas(
        torch.linspace(1, 0, model.calls + 1, device=model.std.device), model.shift
    )
    delta = times.diff()
    values = delta.clone()
    correction = model.correction * delta[1:].square() / delta[:-1]
    values[1:] += correction
    values[:-1] -= correction
    return values


def trajectory(model: Transport, batch: Sample) -> tuple[Tensor, Tensor, Tensor]:
    """Freeze the intermediate states of one rollout for a local projection update.

    args:
        model: frozen flow with a shared linear output projection
        batch: [B,32,H,W] base, noise and target, [B,D,H,W] context
    returns:
        design: [B*H*W,D+1] velocity features weighted by the solver, including the bias
        target: [B*H*W,32] standardized displacement from initial noise to teacher output
        prediction: [B*H*W,32] actual student displacement before changing the projection
    """
    fields = []
    handle = model.predictor.output.register_forward_pre_hook(
        lambda module, inputs: fields.append(inputs[0])
    )
    try:
        actual = model.sample(batch.base, batch.shared, batch.noise)
    finally:
        handle.remove()
    weights = factors(model)
    features = sum(value.float() * w for value, w in zip(fields, weights, strict=True))
    design = features.flatten(0, 2)
    design = torch.cat((design, torch.ones_like(design[:, :1]) * weights.sum()), 1)

    def displacement(raw: Tensor) -> Tensor:
        """Convert raw [B,32,H,W] Ay means to standardized [B*H*W,32] updates."""
        code = (raw - model.center.float()) / model.scale.float()
        state = (code - batch.base.float()) / model.std.float()
        return (state - batch.noise.float()).movedim(1, -1).flatten(0, 2)

    return design, displacement(batch.target), displacement(actual)


@torch.no_grad()
def refine(
    model: Transport,
    batches: list[Sample],
    iterations: int,
    ridge: float = 0.002,
    step: float = 0.8,
) -> tuple[dict[str, Tensor], list[float]]:
    """Recompute intermediate states between anchored ridge fits. Restore the original model on exit.

    args:
        model: frozen decoder retaining the chosen blocks, with all gain changes already applied
        batches: training samples with matched initial noise and teacher targets
        iterations: positive number of linear projection fits
        ridge: weight penalty relative to the mean design column energy
        step: interpolation coefficient toward each solve
    returns:
        state: FP32 projection weight [32,D] and bias [32] on CPU from the best fit iteration
        losses: initial and successive RMS errors on the calibration inputs
    """
    if (
        model.training
        or iterations < 1
        or not batches
        or not 0 < ridge < math.inf
        or not 0 < step <= 1
    ):
        raise ValueError("Expected frozen model and positive fit parameters")
    layer = model.predictor.output
    original = {k: v.clone() for k, v in layer.state_dict().items()}
    anchor = torch.cat([layer.weight, layer.bias[:, None]], 1).T.double()
    current = anchor
    best = current
    losses = [distance(model, batches)]
    try:
        for _ in range(iterations):
            gram = torch.zeros(
                (anchor.shape[0], anchor.shape[0]), device=anchor.device, dtype=torch.float64
            )
            rhs = torch.zeros_like(anchor)
            for example in batches:
                x, y, _ = trajectory(model, example)
                inputs = x.double()
                gram.addmm_(inputs.T, inputs)
                rhs.addmm_(inputs.T, y.double())
            penalty = gram.diagonal()[:-1].mean() * ridge
            gram.diagonal()[:-1].add_(penalty)
            rhs[:-1].add_(anchor[:-1] * penalty)
            proposal = torch.linalg.solve(gram, rhs)
            current = current.lerp(proposal, step)
            layer.weight.copy_(current[:-1].T)
            layer.bias.copy_(current[-1])
            value = distance(model, batches)
            if not math.isfinite(value):
                raise FloatingPointError("Invalid trajectory calibration")
            if value < min(losses):
                best = current
            losses.append(value)
    finally:
        layer.load_state_dict(original)
    return {
        "predictor.output.weight": best[:-1].T.contiguous().float().cpu(),
        "predictor.output.bias": best[-1].contiguous().float().cpu(),
    }, losses
