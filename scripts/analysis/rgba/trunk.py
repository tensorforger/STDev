"""Audit channel sharing and resampling fusion throughout a compressed KVAE against explicit lifts."""

import argparse
import json
import sys
from pathlib import Path
from types import ModuleType

import torch
from torch import nn

from stdev.paths import RESEARCH_DIRECTORY, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from interface import (
    MixedCrops,
    PXSDownsample,
    PXSUpsample,
    ResnetBlock2D,
    SpatialSelfAttention2D,
    apply_norm,
)
from structure import OUT, cost, module


@torch.no_grad()
def verify(base: nn.Module, model: nn.Module, config: ModuleType) -> dict:
    """Compare explicit unpruning and full-width convolution with every modified FP32 operator."""
    hidden = torch.load(
        TRAINING_DATA_DIRECTORY / "ar10_gray_hidden_0133" / "blocks.pt",
        map_location="cpu",
        weights_only=True,
    )["blocks"]
    maps = torch.load(
        TRAINING_DATA_DIRECTORY / "ar10_gray_trunk_0133" / "maps.pt",
        map_location="cpu",
        weights_only=True,
    )["groups"]
    errors = {}

    def check(name: str, left: torch.Tensor, right: torch.Tensor) -> None:
        """Check paired FP32 [1,C,h,w] test activations with added tolerance for summation order."""
        torch.testing.assert_close(left, right, rtol=6e-4, atol=5e-4, msg=lambda s: f"{name} {s}")
        errors[name] = float((left - right).abs().max())

    def selected(name: str, width: int) -> torch.Tensor:
        """Shared [k] input indices."""
        phase = name.split(".")[0]
        if config.TRUNK_BRANCH not in ("both", phase):
            return torch.arange(width)
        return maps[phase + str(width)][str(config.TRUNK_DIVISOR)]["indices"]

    def lifted(name: str, x: torch.Tensor) -> torch.Tensor:
        """Select then explicitly expand a [B,C,H,W] activation at a single consumer."""
        phase = name.split(".")[0]
        if config.TRUNK_BRANCH not in ("both", phase):
            return x
        group = maps[phase + str(x.size(1))][str(config.TRUNK_DIVISOR)]
        matrix = group["sites"][name]["lift"]
        return torch.einsum("ck,bkhw->bchw", matrix, x[:, group["indices"]])

    for name, parent in base.named_modules():
        phase = name.split(".")[0]
        code = torch.randn(1, config.EXTRA, 2, 2) if phase == "decoder" else None
        if isinstance(parent, ResnetBlock2D):
            if name not in dict(model.named_modules()):
                assert config.REDUCE_DEPTH
                continue
            block = model.get_submodule(name)
            x = torch.randn(1, parent.in_channels, 8, 8)
            start = selected(name, parent.in_channels)
            end = selected(name, parent.out_channels)
            inputs = parent.nonlinearity(apply_norm(parent.norm1, x, code))
            first = parent.conv1(lifted(name + ".conv1", inputs))
            mid = parent.nonlinearity(apply_norm(parent.norm2, first, code))
            if parent.conv1.out_channels != block.conv1.out_channels:
                record = hidden[name]["maps"][str(config.SHRINK)]
                mid = torch.einsum("ck,bkhw->bchw", record["lift"], mid[:, record["indices"]])
            skip = (
                x
                if parent.in_channels == parent.out_channels
                else parent.nin_shortcut(lifted(name + ".nin_shortcut", x))
            )
            expect = (skip + parent.conv2(mid))[:, end]
            check(name, expect, block(x[:, start], code))
        elif isinstance(parent, SpatialSelfAttention2D):
            width = parent.q.in_channels
            x = torch.randn(1, width, 13, 16)
            keep = selected(name, width)
            if len(keep) < width:
                maps_path = TRAINING_DATA_DIRECTORY / "ar10_gray_attention_0133" / "attention.pt"
                record = torch.load(maps_path, map_location="cpu", weights_only=True)
                lift = record["maps"][phase][str(config.TRUNK_DIVISOR)]["lift"]
                expanded = torch.einsum("ck,bkhw->bchw", lift, x[:, keep])
            else:
                expanded = x
            check(name, parent(expanded)[:, keep], model.get_submodule(name)(x[:, keep]))
        elif isinstance(parent, (PXSDownsample, PXSUpsample)):
            width = parent.spatial_conv.in_channels
            x = torch.randn(1, width, 12, 16)
            keep = selected(name, width)
            expect = parent(lifted(name, x))[:, keep]
            check(name, expect, model.get_submodule(name)(x[:, keep]))
        elif name in ("encoder.conv_in", "decoder.conv_in"):
            x = torch.randn(1, parent.in_channels, 8, 8)
            keep = selected(name, parent.out_channels)
            check(name, parent(x)[:, keep], model.get_submodule(name)(x))
        elif name in ("encoder.conv_out", "decoder.conv_out"):
            x = torch.randn(1, parent.in_channels, 8, 8)
            keep = selected(name, parent.in_channels)
            source = getattr(base, phase)
            target = getattr(model, phase)
            full = source.nonlinearity(apply_norm(source.norm_out, x, code))
            narrow = target.nonlinearity(apply_norm(target.norm_out, x[:, keep], code))
            check(name, parent(lifted(name, full)), target.conv_out(narrow))
    assert len(errors) >= 26
    return dict(
        blocks=len(errors) - 12,
        sites=len(errors),
        max_error=max(errors.values()),
        worst=max(errors, key=errors.get),
    )


def audit(reference: str, names: list[str]) -> None:
    config = module(reference)
    torch.manual_seed(91)
    base = config.AlphaCodec(pretrained=True).eval().to(memory_format=torch.channels_last)
    crop = iter(MixedCrops(719))
    parts = [torch.from_numpy(next(crop)[0][2:, 64:192, 64:192, 3].copy()) for _ in range(3)]
    frames = torch.cat(parts, 0)[:, None].float() / 127.5 - 1
    OUT.mkdir(exist_ok=True, parents=True)
    results = {reference: cost(base, frames)}
    print(reference, results[reference], flush=True)
    for name in names:
        candidate = module(name)
        assert candidate.EXTRA == config.EXTRA
        torch.manual_seed(91)
        model = candidate.AlphaCodec(pretrained=True).eval()
        assert not any(
            isinstance(m, (nn.GroupNorm, nn.BatchNorm2d, nn.InstanceNorm2d))
            for m in model.modules()
        )
        details = verify(base, model, candidate)
        blank = candidate.AlphaCodec(pretrained=False)
        blank.load_state_dict(model.state_dict(), strict=True)
        del blank
        metrics = cost(model.to(memory_format=torch.channels_last), frames)
        results[name] = dict(**details, **metrics)
        print(name, results[name], flush=True)
        del model
    tag = reference + "-" + names[0] + "-" + names[-1]
    (OUT / (tag + ".json")).write_text(json.dumps(results, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(10)
    audit(args.reference, args.models)


if __name__ == "__main__":
    main()
