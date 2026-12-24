"""Check that an aligned high-pass critic sees repeated bias phases and separates the two gradients."""

import sys

import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from grid_v1 import GridCritic
from texture_v1 import adversarial


def check(period: int) -> None:
    model = GridCritic(period)
    uniform = torch.full((2, 3, 96, 128), 0.25)
    pattern = torch.randn(1, 3, period, period) * 0.01
    noisy = uniform + pattern.repeat(1, 1, 96 // period, 128 // period)
    torch.testing.assert_close(model(uniform), model(2 * uniform))
    assert (model(uniform) - model(noisy)).abs().mean() > 0.01
    noisy.requires_grad_(True)
    gen, critic = adversarial(model, noisy, uniform)
    gen.backward()
    assert noisy.grad.abs().sum() > 0
    original = noisy.grad.clone()
    assert not any(p.grad is not None for p in model.parameters())
    critic.backward()
    torch.testing.assert_close(original, noisy.grad)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    print(period, gen.item(), critic.item(), original.norm().item())


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(4811)
    check(8)
    check(16)


if __name__ == "__main__":
    main()
