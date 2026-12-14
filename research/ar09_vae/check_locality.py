"""Check both directions independently for wraparound or image-wide dependencies."""

import argparse
from pathlib import Path

import torch
from torch import nn

from stdev.benchmark.run_files import load_run


@torch.inference_mode()
def check(model: nn.Module, side: int) -> None:
    """Compare opposite corners after a large perturbation at fixed shape and RNG."""
    for method, shape, size in [
        (model.encode, (1, 3, side, side), 64),
        (model.decode, (1, 32, 1, side // 8, side // 8), 8),
    ]:
        sample = torch.rand(shape, device="cuda")
        torch.manual_seed(0)
        reference = method(sample)
        assert reference.isfinite().all()
        for axis in (-1, -2):
            changed = sample.clone()
            changed.narrow(axis, 0, size).fill_(0)
            torch.manual_seed(0)
            difference = (method(changed) - reference).abs()
            band = difference.shape[axis] // 16
            near = difference.narrow(axis, 0, band).max().item()
            far = difference.narrow(axis, difference.shape[axis] - band, band).max().item()
            print(method.__name__, axis, "near", near, "far", far)
            assert near > 0 and far == 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--side", type=int, default=1024)
    parser.add_argument("--random", action="store_true")
    arguments = parser.parse_args()
    for path in arguments.runs:
        print(path)
        run = load_run(path)
        model = run.build().cuda().bfloat16().eval() if arguments.random else run.load(False)
        check(model, arguments.side)


if __name__ == "__main__":
    main()
