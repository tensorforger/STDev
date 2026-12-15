"""Measure initializer accuracy on training pairs disjoint from the fit."""

import sys
import time

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from stdev.paths import RESEARCH_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar11_ayvae"))
from interface import DATA, Pairs


@torch.no_grad()
def alignment(
    source: str, seed: int, count: int = 1024, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate a pointwise map to normalized LR Ay codes.

    Return [32,C] coefficients and [32] bias in FP32, with C=64 for Qwen,
    128 for packed FLUX.2. Use 128 locations per paired 4KLSDB image.
    """
    sources = Pairs(source, seed)
    low = Pairs("low", seed)
    source_stats = load_file(DATA / f"{source}.safetensors", device=device)
    low_stats = load_file(DATA / "low.safetensors", device=device)
    index = sources.random.choice(20000, size=count, replace=False)
    gram = cross = 0
    for start in range(0, count, 16):
        batch = index[start : start + 16]
        y, x = sources.random.integers(64, size=(2, len(batch), 128))

        def read(pairs: Pairs, name: str, pack: bool) -> torch.Tensor:
            """[B*128,C] aligned FP32 training positions, with optional channel packing."""
            arrays = pairs.arrays[name]
            values = []
            for sample, rows, columns in zip(batch, y, x):
                image = arrays[sample // 629][sample % 629]
                if pack:
                    positions = np.stack(
                        [
                            image[:, 2 * rows + i, 2 * columns + j]
                            for i in range(2)
                            for j in range(2)
                        ],
                        axis=1,
                    )
                    values.append(positions.reshape(-1, len(rows)))
                else:
                    values.append(image[:, rows, columns])
            return torch.from_numpy(np.concatenate(values, axis=1).T.copy()).to(
                device, torch.float32
            )

        data = read(sources, source, source == "flux")
        center = (
            source_stats["source_center"].flatten().repeat_interleave(4 if source == "flux" else 1)
        )
        scale = (
            source_stats["source_scale"].flatten().repeat_interleave(4 if source == "flux" else 1)
        )
        data = (data - center) / scale
        data = functional.pad(data, (0, 1), value=1)
        target = (read(low, "low", False) - low_stats["center"].flatten()) / low_stats[
            "scale"
        ].flatten()
        gram = gram + (data.T @ data).double()
        cross = cross + (data.T @ target).double()
    gram.diagonal().add_(gram.diagonal().mean() * 1e-4)
    coefficient = torch.linalg.solve(gram, cross).T.float()
    return coefficient[:, :-1], coefficient[:, -1]


@torch.no_grad()
def compose(
    kernel: torch.Tensor, weight: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold [32,C] and [32] into [D,32,3,3] with exact zero-padding behavior.

    Return the [D,C,3,3] convolution and a [C] offset applied before padding.
    The original D-channel convolution bias stays unchanged.
    """
    center = torch.linalg.lstsq(weight.double(), offset.double()).solution.float()
    torch.testing.assert_close(weight @ center, offset, rtol=2e-5, atol=2e-5)
    return torch.einsum("ochw,ci->oihw", kernel, weight).contiguous(), center


@torch.no_grad()
def evaluate(source: str) -> None:
    start = time.monotonic()
    weight, bias = alignment(source, 121, device="cpu")
    print(source, "fit seconds", time.monotonic() - start, flush=True)
    inputs = Pairs(source, 121)
    targets = Pairs("low", 121)
    used = inputs.random.choice(20000, size=1024, replace=False)
    holdout = inputs.random.choice(np.setdiff1d(np.arange(20000), used), size=64, replace=False)

    def read(data: Pairs, key: str) -> torch.Tensor:
        """FP32 [64,C,H,W] source codes."""
        arrays = data.arrays[key]
        return torch.from_numpy(np.stack([arrays[i // 629][i % 629] for i in holdout])).float()

    table = load_file(DATA / f"{source}.safetensors")
    low = load_file(DATA / "low.safetensors")
    x = (read(inputs, source) - table["source_center"]) / table["source_scale"]
    if source == "flux":
        x = functional.pixel_unshuffle(x, 2)
    y = (read(targets, "low") - low["center"]) / low["scale"]
    estimate = functional.conv2d(x, weight[:, :, None, None], bias)
    print(
        "low R2",
        float(
            1 - (estimate - y).square().sum() / (y - y.mean((0, 2, 3), keepdim=True)).square().sum()
        ),
    )
    model = load_file(
        RESEARCH_OUTPUTS_DIRECTORY / "ar11_ayvae/run_0000/checkpoints/model.safetensors"
    )
    kernel = model["source_encoder.input_conv.weight"]
    offset = model["source_encoder.input_conv.bias"]
    mapped, shift = compose(kernel, weight, bias)
    target = functional.conv2d(y, kernel, offset, padding=1)
    output = functional.conv2d(x + shift[None, :, None, None], mapped, offset, padding=1)
    unfused = functional.conv2d(estimate, kernel, offset, padding=1)
    diff = (unfused - output).abs()
    assert diff.norm() / output.norm() < 1e-5
    print(
        "feature R2",
        float(
            1
            - (output - target).square().sum()
            / (target - target.mean((0, 2, 3), keepdim=True)).square().sum()
        ),
        "interior error",
        float(diff[:, :, 1:-1, 1:-1].max()),
        "global contribution",
        float(diff.norm() / output.norm()),
    )


if __name__ == "__main__":
    for name in ("qwen", "flux"):
        evaluate(name)
