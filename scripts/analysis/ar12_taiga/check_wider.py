"""Verify an identity-preserving preview expansion and gradient flow into newly added channels."""

import sys

import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from interface import Plan
from swift_v1 import Swift
from swift_v2 import initialize


def check(source: str, direct: bool, native: int) -> None:
    """Start from random trained-like weights, including every normally zero-initialized layer."""
    old = Swift(source, depth=2, native_depth=native, mid_depth=1, direct=direct)
    with torch.no_grad():
        for parameter in old.parameters():
            if parameter.count_nonzero().item() == 0:
                parameter.normal_(0, 0.01)
    config = dict(
        depth=3,
        native_depth=2,
        mid_depth=2,
        direct=direct,
        kernel=5,
        width=192,
        middle=96,
        fine=48,
        native_width=256,
        context=160,
    )
    grown = Swift(source, **config)
    plan = Plan(9940, source, "wider", architecture="swift_v2", network=config)
    initialize(grown, old.state_dict(), plan)
    stride = old.stride
    inputs = torch.randn(2, 24 if source == "h3" else 32, 160 // stride, 224 // stride)
    with torch.no_grad():
        y = old(inputs)
    z = grown(inputs)
    torch.testing.assert_close(y, z, atol=3e-6, rtol=1e-5)
    z.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in grown.parameters())
    kernel = grown.upsample[0].weight
    assert kernel.grad[:256, 128:].abs().sum() > 0
    print(source, direct, native, (y - z.detach()).abs().max().item())


def main() -> None:
    torch.manual_seed(1541)
    torch.set_num_threads(4)
    for source in ("h3", "flux"):
        for direct in (True, False):
            for native in (0, 2):
                check(source, direct, native)


if __name__ == "__main__":
    main()
