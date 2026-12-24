"""Verify training, full-frame, tiled and least-squares paths of the compressed preview."""

import argparse
import json
import sys

import numpy as np
import torch
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
from interface import Plan
from photos import TAIGA


def test(number: int, count: int) -> None:
    """Check matched 256² projections and large non-square tiles on real masked training means."""
    original = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    configuration = dict(original.network)
    for name in ("mid_depth", "fine_depth", "direct"):
        configuration.pop(name, None)
    configuration["packed"] = True
    plan = Plan(
        9999,
        original.source,
        "compressed preview",
        architecture="packed_v1",
        initial=number,
        network=configuration,
        options=dict(collapse=count),
    )
    model = plan.build().eval().to(memory_format=torch.channels_last)
    source = TAIGA / f"{plan.source}_000.npy"
    index = json.loads((TAIGA / "index.json").read_text())
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "alignment"
    summary = json.loads((folder / f"packed_{number:04d}_{count}.json").read_text())
    parent = original.build(False)
    from safetensors.torch import load_file

    parent.load_state_dict(load_file(original.output() / "checkpoints" / "model.safetensors"))
    parent.eval().to(memory_format=torch.channels_last)
    means = np.load(source, mmap_mode="r")
    stride = model.stride
    with torch.no_grad():
        errors = []
        for start in range(count, count + summary["check"], 8):
            rows = [r for _, r in index[start : start + 8]]
            frame = (
                torch.from_numpy(means[rows]).float().contiguous(memory_format=torch.channels_last)
            )
            codes = frame[
                :, :, 384 // stride : 640 // stride, 384 // stride : 640 // stride
            ].contiguous(memory_format=torch.channels_last)
            expected = parent(codes, frame)
            actual = model.decode_crop(codes, frame, torch.full((len(codes), 2), 384))
            errors.append((actual - expected).square().mean((1, 2, 3)))
        mismatch = torch.cat(errors).mean().sqrt().item() * 127.5
        assert abs(mismatch - summary["distillation_rms"]) < 1e-3
        sample = frame[:2, :, : 400 // stride, : 624 // stride]
        full = model.decode(sample)
        tiled = model.decode(sample, core=128)
        torch.testing.assert_close(full, tiled, rtol=1e-5, atol=5e-5)
        phases = model.head[0](model.features(sample, model.context(sample))[0])
        torch.testing.assert_close(
            functional.pixel_unshuffle(full * 2 - 1, 8), phases, rtol=1e-5, atol=5e-6
        )
    model.decode_crop(codes, frame, torch.full((len(codes), 2), 384)).abs().mean().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all()
    print(
        number,
        "projection error",
        round(mismatch, 4),
        "tiled",
        float((full - tiled).abs().max()),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("parents", nargs="+", type=int)
    parser.add_argument("--count", type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(5)
    for number in args.parents:
        test(number, args.count)


if __name__ == "__main__":
    main()
