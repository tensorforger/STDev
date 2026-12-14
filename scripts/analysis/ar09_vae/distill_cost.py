"""Audit decoder shapes, weight allocations and operation counts without using a GPU."""

import argparse
import collections
import sys
from pathlib import Path

import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import ROOT
from response_controls import write_json


def measure(name: str, side: int) -> dict:
    """Trace convolution and projection shapes on the meta device at a fixed image resolution."""
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
    model = run.build().eval().to(device="meta", dtype=torch.bfloat16)
    ledger = collections.defaultdict(collections.Counter)
    hooks = []

    def trace(block: nn.Module, args: tuple, out: torch.Tensor) -> None:
        """Count dense products and output elements for activated [B,C,H,W] or [...,D] shapes."""
        if isinstance(block, nn.Conv2d):
            resolution = out.shape[-1]
            operations = block.weight.numel() * out.shape[0] * out.shape[-2] * out.shape[-1]
            kind = "convolution"
        elif isinstance(block, nn.Linear):
            resolution = side // 8
            operations = out.numel() * block.in_features
            kind = "linear"
        else:
            return
        ledger[str(resolution)]["macs"] += operations
        ledger[str(resolution)]["activations"] += out.numel()
        ledger[str(resolution)]["params"] += sum(p.numel() for p in block.parameters())
        ledger[str(resolution)][kind] += 1

    for layer in model.decoder.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            hooks.append(layer.register_forward_hook(trace))
        assert not isinstance(layer, (nn.GroupNorm, nn.InstanceNorm2d, nn.BatchNorm2d))
    try:
        latents = torch.zeros(1, 32, 1, side // 8, side // 8, device="meta", dtype=torch.bfloat16)
        assert model.decode(latents).shape == (1, 3, side, side)
    finally:
        for hook in hooks:
            hook.remove()
    params = sum(p.numel() for p in model.decoder.parameters())
    dense = sum(values["params"] for values in ledger.values())
    assert dense <= params
    result = dict(
        name=name,
        side=side,
        parameters=params,
        norm_and_other=params - dense,
        per_resolution=dict(ledger),
        **{
            key: sum(value[key] for value in ledger.values())
            for key in ("macs", "convolution", "linear", "activations")
        },
    )
    write_json(ROOT / "cost" / f"{name}_{side}.json", result)
    print(
        name,
        params,
        result["convolution"],
        result["linear"],
        round(result["macs"] / 1e9, 3),
        round(result["activations"] / 1e6, 2),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--side", type=int, default=1024)
    args = parser.parse_args()
    for name in args.names:
        measure(name, args.side)
