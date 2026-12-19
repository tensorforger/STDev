"""Test four position-specific ridge fits on matched training and validation samples."""

import torch
from safetensors.torch import load_file
from torch.nn import functional

from stdev.pipelines.ayvae.translator import ROOT, pairs


def main() -> None:
    data = pairs()
    stats = load_file(ROOT / "ridge.safetensors")
    train = torch.zeros(4, 321, 321, dtype=torch.float64)
    validation = torch.zeros_like(train)
    coords = torch.arange(0, 128, 3)
    phases = (2 * (coords[:, None] % 2) + coords[None, :] % 2).flatten()
    for i in range(640):
        row = torch.tensor(data[i % 8][i // 8]).float()[None]
        source, target = row.chunk(2, 1)
        patches = functional.unfold(source, 3, padding=1, stride=3)
        target = ((target - stats["center"]) / stats["scale"])[:, :, ::3, ::3].flatten(2)
        samples = torch.cat([patches, torch.ones_like(patches[:, :1]), target], 1)[0].T.double()
        gram = validation if i < 128 else train
        for phase in range(4):
            subset = samples[phases == phase]
            gram[phase].addmm_(subset.T, subset)
    for name, gram in [("shared", train.sum(0, keepdim=True)), ("phased", train)]:
        gram = gram / gram[:, 288:289, 288:289]
        matrix = torch.linalg.solve(
            gram[:, :289, :289] + 1e-5 * torch.eye(289, dtype=gram.dtype), gram[:, :289, 289:]
        )
        error = torch.cat([matrix, -torch.eye(32, dtype=gram.dtype).expand(len(matrix), -1, -1)], 1)
        mse = (error.mT @ validation @ error).sum(0).diag() / validation[:, 288, 288].sum()
        print(name, mse.mean().item(), (mse / stats["std"].flatten().square()).mean().item())


if __name__ == "__main__":
    main()
