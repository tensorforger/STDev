"""Validate two-draw values and gradients against a symmetric pair with both paths differentiable."""

import sys

import torch
from torch import Tensor, nn

from stdev.paths import MODELS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from energy_v1 import TwoDraws
from interface import Plan
from texture_v1 import Objective


def distance(
    loss: TwoDraws, source: Tensor, target: Tensor, other: Tensor
) -> tuple[Tensor, Tensor]:
    """Signed floating [B,3,H,W] draws and reference to scalar half-distances."""
    loss.alternate = other.detach()
    _, _, _, rgb, features = loss(source, target)
    return rgb, features


def main() -> None:
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.set_num_threads(5)
    torch.manual_seed(715)
    options = dict(critic="features")
    plan = Plan(9983, "h3", "coupled gradient check", options=options)
    wrapper = nn.Module()
    wrapper.original = Objective(options, 0.0)
    wrapper.band = wrapper.quantile = wrapper.span = wrapper.penalty = 0
    loss = TwoDraws(wrapper, plan)
    a, b = [(torch.rand(1, 3, 64, 64) * 2 - 1).requires_grad_() for _ in range(2)]
    y = torch.rand_like(a) * 2 - 1
    first = distance(loss, a, y, b)
    second = distance(loss, b, y, a)
    expected_rgb = (a - b).abs().mean() * 0.5
    expected_features = wrapper.original.features(a, b)[0] * 0.5
    loss.outputs.clear()
    estimates = [(x + y) * 0.5 for x, y in zip(first, second, strict=True)]
    for estimate, expected in zip(estimates, (expected_rgb, expected_features), strict=True):
        torch.testing.assert_close(estimate, expected)
        reference = torch.autograd.grad(expected, (a, b), retain_graph=True)
        actual = torch.autograd.grad(estimate, (a, b), retain_graph=True)
        errors = []
        for g, h in zip(actual, reference, strict=True):
            torch.testing.assert_close(g, h, rtol=1e-4, atol=2e-7)
            errors.append((g - h).abs().max().item())
        print(estimate.detach().item(), errors, flush=True)


if __name__ == "__main__":
    main()
