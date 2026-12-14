"""Distinguish a learned phase pattern from precision loss in the independent alpha branch."""

import argparse
import copy
import json
import sys

import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "precision"


def branch(codec: nn.Module, opacity: torch.Tensor, last: nn.Module | None = None) -> torch.Tensor:
    """Straight opacity [B,1,H,W] in [0,1] to unclamped [B,1,H,W] in the first split architecture."""
    dtype = next(codec.parameters()).dtype
    features = codec.stem((opacity * 2 - 1).to(dtype).contiguous(memory_format=torch.channels_last))
    for stage in codec.down:
        features = stage(features)
    means = codec.to_code(features).chunk(2, dim=1)[0].contiguous(memory_format=torch.channels_last)
    state = codec.from_code(means)
    for stage in codec.up:
        state = stage(state)
    residual = codec.output(state) if last is None else last(codec.output[:-1](state).float())
    return (residual.float() + 2) * 0.5


def summarize(output: torch.Tensor, original: torch.Tensor) -> dict:
    """Raw [B,1,H,W] output versus source opacity at the centers of several flat planes."""
    rows = {}
    for actual, desired in zip(output, original, strict=True):
        target = round(float(desired[0, 0, 0]) * 255)
        x = actual[0, 64:-64, 64:-64] * 255
        profile = x.reshape(x.size(0) // 8, 8, x.size(1) // 8, 8).mean((0, 2))
        rounded = x.clamp(0, 255).round()
        rows[str(target)] = dict(
            mean=float(x.mean()),
            minimum=float(x.min()),
            maximum=float(x.max()),
            phase_std=float(profile.std(correction=0)),
            rounded_mean=float(rounded.mean()),
            mae=float((rounded - target).abs().mean()),
            incorrect=float((rounded != target).float().mean()),
        )
    return rows


@torch.inference_mode()
def measure(name: str, device: str) -> None:
    run = load_run(PHASE / "runs" / f"run_{name}.py")
    module = sys.modules[type(run).__module__]
    assert module.SPLIT and module.ENCODER_FLOW == module.DECODER_FLOW == "none"
    assert not hasattr(module, "smooth_opacity")
    vae = run.load(device=device, dtype=torch.float32)
    full = vae.alpha
    reduced = copy.deepcopy(full).to(dtype=torch.bfloat16)
    levels = [0, 1, 2, 4, 8, 16, 32, 64, 96, 127, 128, 160, 192, 223, 239, 247, 251, 253, 254, 255]
    opacity = (
        torch.tensor(levels, dtype=torch.float32, device=device)
        .view(-1, 1, 1, 1)
        .expand(-1, 1, 192, 192)
        / 255
    )
    outputs = dict(
        fp32=branch(full, opacity),
        bf16=branch(reduced, opacity),
        head=branch(reduced, opacity, full.output[-1]),
    )
    pixels = torch.rand(
        1, 4, 64, 128, device=device, generator=torch.Generator(device=device).manual_seed(652)
    )
    for key, codec, dtype in (("fp32", full, torch.float32), ("bf16", reduced, torch.bfloat16)):
        vae.to(dtype=dtype)
        check = vae.decode(vae.encode(pixels))[:, 3:]
        predicted = branch(codec, pixels[:, 3:])
        error = float((predicted - check).abs().max())
        assert error < 1e-4, error
    result = dict(name=name, device=device, levels=levels)
    for key, values in outputs.items():
        data = summarize(values, opacity)
        result[key] = data
        print(
            name,
            key,
            "mean, phase SD, byte MAE at 0/1/128/255",
            *[
                tuple(round(data[i][k], 4) for k in ("mean", "phase_std", "mae"))
                for i in ("0", "1", "128", "255")
            ],
            flush=True,
        )
    file = OUT / f"{name}-{device}.json"
    file.parent.mkdir(exist_ok=True, parents=True)
    file.write_text(json.dumps(result, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    for name in args.names:
        measure(name, args.device)


if __name__ == "__main__":
    main()
