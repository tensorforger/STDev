"""Fit the packed linear projection on 1024 aligned training pairs."""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from stdev.pipelines.ayvae.pretrain.config import STATISTICS
from stdev.pipelines.ayvae.rgb_source import SOURCES, pair_root
from stdev.pipelines.ayvae.translator import MING_ROOT, QWEN_ROOT


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ming", action="store_true")
    parser.add_argument("--rgb", choices=SOURCES)
    args = parser.parse_args()
    root = pair_root(args.rgb) if args.rgb else MING_ROOT if args.ming else QWEN_ROOT
    width = SOURCES[args.rgb][-1] if args.rgb else 64
    channels = 32 if args.rgb else 48
    inputs = width * 9 + 1
    total = inputs + channels * 4
    idx = len(json.loads((root / "plan.json").read_text())["records"]) - 1
    data = [np.load(root / f"{idx}_{rank}.npy", mmap_mode="r") for rank in range(8)]
    stats = {
        k: v.flatten()[:channels].reshape(1, channels, 1, 1).cuda().float()
        for k, v in load_file(STATISTICS).items()
        if k in ["center", "scale"]
    }
    gram = torch.zeros(total, total, device="cuda", dtype=torch.float64)
    for i in range(16, 144):
        codes = torch.tensor(np.stack([arr[i] for arr in data]), device="cuda").float()
        source = functional.pixel_unshuffle(codes[:, : width // 4], 2)
        target = functional.pixel_unshuffle(
            (codes[:, width // 4 :] - stats["center"]) / stats["scale"], 2
        )
        patches = functional.unfold(source, 3, padding=1, stride=2)
        samples = (
            torch.cat(
                [patches, torch.ones_like(patches[:, :1]), target[:, :, ::2, ::2].flatten(2)], 1
            )
            .transpose(1, 2)
            .reshape(-1, total)
        )
        gram.add_(samples.T @ samples)
    gram /= gram[inputs - 1, inputs - 1].item()
    solution = torch.linalg.solve(
        gram[:inputs, :inputs] + 1e-5 * torch.eye(inputs, device="cuda"), gram[:inputs, inputs:]
    )
    variance = (
        (gram[inputs:, inputs:] - gram[inputs:, :inputs] @ solution)
        .diag()
        .reshape(channels, 4)
        .mean(1)
    )
    assert (variance > 0).all() and variance.isfinite().all()
    stats.update(
        kernel=solution[:-1].T.reshape(channels * 4, width, 3, 3).contiguous().float(),
        bias=solution[-1].float(),
        std=variance.sqrt().float().reshape(1, channels, 1, 1),
    )
    print("residual std", stats["std"].flatten().tolist())
    save_file(stats, root / "ridge.safetensors")


if __name__ == "__main__":
    main()
