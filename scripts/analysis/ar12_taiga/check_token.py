"""Check generator and discriminator separation for the additional token head."""

import sys

import torch

from stdev.paths import MODELS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from distribution_v1 import Distribution
from texture_v1 import Objective
from token_v1 import TokenLoss, token_critic


def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(224)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    config = dict(critic="features", representation="dino", distribution=0.2)
    base = Objective(config, 0.6).to(memory_format=torch.channels_last)
    previous = Distribution(base, config)
    extra = token_critic().to(memory_format=torch.channels_last)
    extended = TokenLoss(previous, extra, 0.35)
    image = (torch.rand(2, 3, 256, 256) - 0.5) * 1.8
    result = (image + torch.randn_like(image) * 0.1).requires_grad_(True)
    with torch.no_grad():
        baseline = previous(result, image)
    metrics = extended(result, image)
    for index in (0, 3, 4):
        torch.testing.assert_close(baseline[index], metrics[index], rtol=1e-5, atol=1e-6)
    distance, gen, hinge, displacement, cosine = metrics
    params = list(extra.parameters()) + list(base.critic.parameters())
    expected = 0.25 * distance + 0.01 * gen + 0.2 * displacement + 0.05 * cosine
    expected.backward()
    if any(p.grad is not None for p in params):
        raise AssertionError("Critic weights affected by decoder loss")
    before = result.grad.clone()
    if before.abs().max() == 0 or not before.isfinite().all():
        raise AssertionError("Invalid RGB gradient")
    hinge.backward()
    if any(p.grad is None or not p.grad.isfinite().all() for p in params):
        raise AssertionError("Invalid critic gradient")
    torch.testing.assert_close(before, result.grad, atol=0, rtol=0)
    print(
        "RGB RMS × count",
        float(before.square().mean().sqrt() * before.numel()),
        "critic",
        float(hinge.detach()),
        "parameters",
        sum(p.numel() for p in extra.parameters()),
    )


if __name__ == "__main__":
    main()
