"""Compare a collapsed Taiga one-call decoder with the original operations and check feature tiling."""

import argparse
import sys

import torch

from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.ayvae.translator import align
from stdev.pipelines.taiga.bridge import Bridge, run_group, tiled_group

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from bridge_v1 import Adapted, load_original, transfer
from conditioned_v1 import teacher


def compare(source: str, readout: str) -> None:
    original, stats = load_original(source)
    model = Adapted(source, readout=readout)
    transfer(model, original, stats)
    model.eval().to(memory_format=torch.channels_last)
    codes = (
        torch.randn(1, 24 if source == "h3" else 32, 128 // model.stride, 256 // model.stride) * 0.5
    )
    noise = model.noise_for(codes)
    base = align(codes, stats)
    zeros = torch.zeros(1)
    ones = torch.ones(1)
    velocity = original(noise, ones, codes, base, zeros, zeros.bool(), ones)
    raw = (base + (noise - velocity) * stats["std"]) * stats["scale"] + stats["center"]
    projected = model.project(codes, model.condition(codes), noise)
    errors = (projected - raw).abs()
    print(source, readout, "projection", errors.max().item(), errors.mean().item(), flush=True)
    torch.testing.assert_close(raw, projected, rtol=2e-4, atol=2e-4)
    if readout == "medium":
        original_pixels, alpha = teacher()
        opaque = alpha.view(1, -1, 1, 1).expand(1, -1, *raw.shape[-2:])
        reference = original_pixels(torch.cat((raw, opaque), 1))[:, :3] * 0.5 + 0.5
    else:
        reference = model.rgb(raw) * 0.5 + 0.5
    actual = model.decode(codes, noise=noise)
    print(
        source,
        readout,
        "RGB",
        float((actual - reference).abs().max()),
        float((actual - reference).abs().mean()),
        flush=True,
    )
    torch.testing.assert_close(actual, reference, rtol=2e-4, atol=2e-4)


def geometry(source: str) -> None:
    model = Bridge(source, depth=6, width=64, hidden=128, context=64, context_depth=1)
    model.eval().to(memory_format=torch.channels_last)
    codes = torch.randn(1, 24 if source == "h3" else 32, 688 // model.stride, 784 // model.stride)
    noise = model.noise_for(codes)
    tokens = torch.randn(1, 88, 104, 64)
    shared = model.condition(codes)
    raw = model.project(codes, shared, noise, 0)
    for n in (2, 4, 6):
        hidden = tiled_group(tokens, model.blocks[:n], 192)
        whole = run_group(tokens, model.blocks[:n])
        torch.testing.assert_close(whole, hidden, rtol=1e-4, atol=1e-4)
        tiled = model.project(codes, shared, noise, 192, n)
        torch.testing.assert_close(raw, tiled, rtol=1e-4, atol=1e-4)
        print(
            source,
            n,
            "layer",
            float((whole - hidden).abs().max()),
            "projection",
            float((raw - tiled).abs().max()),
            flush=True,
        )
    full = model.decode(codes, noise=noise)
    stitched = model.decode(codes, core=384, noise=noise, group=4)
    torch.testing.assert_close(full, stitched, rtol=2e-4, atol=2e-4)
    print(source, "tiled RGB", float((stitched - full).abs().max()), flush=True)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["h3", "flux"], nargs="+", default=["h3", "flux"])
    parser.add_argument("--readout", choices=["high", "medium"], nargs="+", default=["medium"])
    parser.add_argument("--skip-geometry", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(329)
    for source in args.source:
        for readout in args.readout:
            compare(source, readout)
        if not args.skip_geometry:
            geometry(source)


if __name__ == "__main__":
    main()
