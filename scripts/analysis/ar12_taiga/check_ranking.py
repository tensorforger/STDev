"""Ensure the paired token objective changes only the token discriminator update."""

import sys

import torch
from torch import Tensor

from stdev.paths import MODELS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from distribution_v1 import Distribution
from paired_head_v1 import criterion
from ranking_v1 import RankedTokens
from texture_v1 import Objective
from token_v1 import TokenLoss, token_critic


def derivatives(
    objective: torch.nn.Module,
    head: torch.nn.Module,
    vgg: torch.nn.Module,
    result: Tensor,
    image: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Signed [2,3,256,256] pairs to loss vector, RGB derivatives, flat token and VGG derivatives."""
    objective.zero_grad(set_to_none=True)
    result = result.detach().requires_grad_()
    metrics = objective(result, image)
    distance, gen, hinge, displacement, cosine = metrics
    params = list(head.parameters()) + list(vgg.parameters())
    total = 0.25 * distance + 0.01 * gen + 0.2 * displacement + 0.05 * cosine
    total.backward()
    if any(p.grad is not None for p in params):
        raise AssertionError("Leaked into discriminator")
    before = result.grad.clone()
    hinge.backward()
    if any(p.grad is None or not p.grad.isfinite().all() for p in params):
        raise AssertionError("Missing or nonfinite critic gradient")
    if not before.isfinite().all() or before.abs().amax() == 0:
        raise AssertionError("Invalid RGB derivatives")
    torch.testing.assert_close(before, result.grad, atol=0, rtol=0)
    return (
        torch.stack(metrics).detach(),
        before,
        torch.cat([p.grad.flatten() for p in head.parameters()]),
        torch.cat([p.grad.flatten() for p in vgg.parameters()]),
    )


def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(224)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch/hub"))
    before = []
    for rank in (0.0, 0.5, 1.0):
        real = torch.zeros(16, requires_grad=True)
        predicted = torch.zeros(16, requires_grad=True)
        criterion(real, predicted, rank).backward()
        before.append(torch.stack((real.grad, predicted.grad)))
    torch.testing.assert_close(before[0], before[1], atol=0, rtol=0)
    torch.testing.assert_close(before[0], before[2], atol=0, rtol=0)
    options = dict(critic="features", representation="dino", distribution=0.2)
    base = Objective(options, 0.6).to(memory_format=torch.channels_last)
    previous = Distribution(base, options)
    extra = token_critic().to(memory_format=torch.channels_last)
    original = TokenLoss(previous, extra, 0.35)
    target = (torch.rand(2, 3, 256, 256) - 0.5) * 1.8
    result = target + torch.randn_like(target) * 0.1
    args = extra, base.critic, result, target
    control = derivatives(original, *args)
    for rank in (0.0, 0.5, 1.0):
        altered = derivatives(RankedTokens(previous, extra, 0.35, rank), *args)
        for i in (1, 3):
            torch.testing.assert_close(altered[i], control[i], rtol=0, atol=0)
        for i in (0, 1, 3, 4):
            torch.testing.assert_close(altered[0][i], control[0][i], rtol=0, atol=0)
        if rank == 0:
            torch.testing.assert_close(altered, control, rtol=0, atol=0)
        else:
            if torch.equal(altered[2], control[2]):
                raise AssertionError("Token discriminator did not change")
        print(rank, "critic change", float((altered[2] - control[2]).norm() / control[2].norm()))

    previous.band = 0.0
    disabled = derivatives(RankedTokens(previous, extra, 0.35, 0.0), *args)
    if disabled[0][3] != 0 or torch.equal(disabled[1], control[1]):
        raise AssertionError("Moment gradient was not removed")
    for i in (2, 3):
        torch.testing.assert_close(disabled[i], control[i], rtol=0, atol=0)
    for i in (0, 1, 2, 4):
        torch.testing.assert_close(disabled[0][i], control[0][i], rtol=0, atol=0)
    print("Removed moment loss without changing either critic gradient")


if __name__ == "__main__":
    main()
