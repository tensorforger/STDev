"""Verify that the image-level phase loss equals averaging the single-image batch penalty."""

import sys

import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from image_phase_v1 import per_image_phase
from jitter_v1 import phase_error


def check(period: int) -> None:
    """Verify the scale, gradient and cancellation properties with rectangular RGB inputs."""
    true = torch.rand(4, 3, 48, 80, dtype=torch.float64) * 2 - 1
    guess = torch.randn_like(true, requires_grad=True)
    actual = per_image_phase(guess, true, period)
    expected = torch.stack(
        [phase_error(x[None], y[None], period) for x, y in zip(guess, true, strict=True)]
    ).mean()
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
    derivatives = [torch.autograd.grad(cost, guess)[0] for cost in (actual, expected)]
    torch.testing.assert_close(*derivatives, rtol=1e-12, atol=1e-14)
    offset = torch.randn(4, 3, 1, 1, dtype=torch.float64)
    torch.testing.assert_close(actual, per_image_phase(guess + offset, true, period))
    pattern = torch.arange(period).remainder(2).mul(2).sub(1).double().repeat(48, 80 // period)
    paired = torch.stack((pattern, -pattern))[:, None, :, :].expand(-1, 3, -1, -1)
    blank = torch.zeros_like(paired)
    assert phase_error(paired, blank, period) == 0
    assert per_image_phase(paired, blank, period) == 1
    print(period, float(actual.detach()), (derivatives[0] - derivatives[1]).abs().max().item())


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.manual_seed(1775)
    check(8)
    check(16)
