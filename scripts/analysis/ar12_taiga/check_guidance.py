"""Verify the conditional pixel supervision and detached sampling gradient."""

import sys

import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from guided_v1 import conditional, edges


def main() -> None:
    torch.manual_seed(917)
    rgb = torch.randn(5, 3, 32, 48, dtype=torch.float64)
    teacher = torch.randn_like(rgb)
    output = torch.randn_like(rgb, requires_grad=True)
    baseline, l1, alternate, edge = conditional(output, rgb, None, 0, 0, 0)
    torch.testing.assert_close(baseline, (output - rgb).abs().mean())
    torch.testing.assert_close(l1, baseline)
    assert alternate == edge == 0
    objective, original, distance, edge = conditional(output, rgb, teacher, 0.75, 0, 0.2)
    torch.testing.assert_close(original, baseline)
    torch.testing.assert_close(distance, (teacher - output).abs().mean())
    torch.testing.assert_close(edge, edges(output + 1, teacher))
    torch.testing.assert_close(objective, 0.25 * original + 0.75 * distance + 0.2 * edge)
    derivative = torch.autograd.grad(objective, output)[0]
    assert torch.isfinite(derivative).all() and derivative.abs().sum() > 0
    draw_a = torch.randn_like(output)
    draw_b = torch.randn_like(output)
    one = output * draw_a
    two = output * draw_b
    forward = conditional(one, rgb, two.detach(), 0, 1, 0)[0]
    reverse = conditional(two, rgb, one.detach(), 0, 1, 0)[0]
    estimate = (forward + reverse) * 0.5
    reference = 0.5 * ((one - rgb).abs() + (two - rgb).abs() - (one - two).abs()).mean()
    torch.testing.assert_close(estimate, reference)
    expected = torch.autograd.grad(reference, output, retain_graph=True)[0]
    torch.testing.assert_close(torch.autograd.grad(estimate, output)[0], expected)
    for args in [(teacher, 0.75, 1, 0), (output, 0.75, 0, 0), (None, 0, 1, 0)]:
        try:
            conditional(output, rgb, *args)
        except ValueError:
            continue
        raise AssertionError("Accepted incompatible targets")
    print("Verified matched L1, zero-DC edge loss, teacher weighting and two-draw derivatives")


if __name__ == "__main__":
    main()
