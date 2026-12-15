"""Fit training-only channel scales and fixed 3×3 translator residual bases."""

import argparse
from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import save_file

from stdev.paths import TRAINING_DATA_DIRECTORY

DATA = TRAINING_DATA_DIRECTORY / "ayvae_4klsdb_20k"


def batches(source: str, limit: int = 20000) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Aligned CUDA FP32 [B,C,H,W] source and [B,32,128,128] raw Ay means."""
    seen = 0
    for index in range(32):
        arrays = [np.load(DATA / f"{key}_{index:03d}.npy", mmap_mode="c") for key in (source, "ay")]
        assert len(arrays[0]) == len(arrays[1]) == min(629, 20000 - seen)
        for start in range(0, len(arrays[0]), 16):
            size = min(limit - seen, len(arrays[0]) - start, 16)
            inputs, target = [
                torch.from_numpy(a[start : start + size]).cuda().float() for a in arrays
            ]
            yield inputs, target
            seen += size
            if seen == limit:
                return
    assert seen == limit


class Moments:
    def __init__(self) -> None:
        self.count = 0
        self.total = 0
        self.squares = 0

    def add(self, values: torch.Tensor) -> None:
        """FP32 [B,C,H,W] training samples."""
        self.count += values.numel() // values.shape[1]
        self.total = self.total + values.sum((0, 2, 3), dtype=torch.float64)
        self.squares = self.squares + values.square().sum((0, 2, 3), dtype=torch.float64)

    def finish(self) -> tuple[torch.Tensor, torch.Tensor]:
        """FP32 [1,C,1,1] channel means and population deviations."""
        mean = self.total / self.count
        scale = (self.squares / self.count - mean.square()).sqrt()
        assert torch.isfinite(mean + scale).all() and scale.min() > 0
        return tuple(v.float().view(1, -1, 1, 1) for v in (mean, scale))


def fit(source: str) -> dict[str, torch.Tensor]:
    """FP32 [Cout,Cin,3,3] projection and [Cout] bias, 4 subpixels for Qwen."""
    generator = torch.Generator(device="cuda").manual_seed(110)
    gram, cross = 0, 0
    for inputs, target in batches(source, 4096):
        if source == "qwen":
            target = functional.pixel_unshuffle(target, 2)
        channels = inputs.shape[1]
        columns = functional.unfold(inputs, 3, padding=1).transpose(1, 2)
        indices = torch.randint(
            columns.shape[1], (len(inputs), 256), generator=generator, device="cuda"
        )
        rows = torch.arange(len(inputs), device="cuda")[:, None]
        x = columns[rows, indices].flatten(0, 1)
        x = functional.pad(x, (0, 1), value=1)
        y = target.flatten(2).transpose(1, 2)[rows, indices].flatten(0, 1)
        gram = gram + (x.T @ x).double()
        cross = cross + (x.T @ y).double()
    gram.diagonal().add_(gram.diagonal().mean() * 1e-5)
    solution = torch.linalg.solve(gram, cross).T.float()
    return dict(kernel=solution[:, :-1].reshape(-1, channels, 3, 3), bias=solution[:, -1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["low", "flux", "qwen"])
    source = parser.parse_args().source
    result = {} if source == "low" else fit(source)
    targets, residuals, sources = Moments(), Moments(), Moments()
    for inputs, target in batches(source):
        if source == "low":
            base = functional.interpolate(
                inputs, scale_factor=2, mode="bilinear", align_corners=False
            )
        else:
            base = functional.conv2d(inputs, result["kernel"], result["bias"], padding=1)
            if source == "qwen":
                base = functional.pixel_shuffle(base, 2)
        targets.add(target)
        sources.add(inputs)
        residuals.add(target - base)
    result["center"], result["scale"] = targets.finish()
    result["source_center"], result["source_scale"] = sources.finish()
    result["offset"], result["residual"] = residuals.finish()
    error = result["residual"].square() + result["offset"].square()
    print(
        source,
        "R2",
        (1 - error.sum() / result["scale"].square().sum()).item(),
        "max mean in std",
        (result["offset"] / result["residual"]).abs().max().item(),
    )
    save_file({k: v.cpu().contiguous() for k, v in result.items()}, DATA / f"{source}.safetensors")


if __name__ == "__main__":
    main()
