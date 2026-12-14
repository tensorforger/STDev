"""Check both VAE interfaces and encoder independence on rectangular inputs and partial tiles."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from stdev.paths import EXPORTS_DIRECTORY
from stdev.pipelines.vae.layers import TEST
from stdev.vaes.steppe_rgba_vae import SteppeRGBADecoder, SteppeRGBAVAE

SHAPES = ((8, 8), (16, 48), (96, 152), (504, 776), (656, 216), (640, 1024), (1024, 640))


def examples() -> torch.Tensor:
    """Return two [2,4,1024,1024] straight RGBA mosaics on the GPU, FP32 in [0,1]."""
    data = np.load(TEST / "rgba.npy", mmap_mode="r")
    images = data[np.arange(32) * 31, np.arange(32) % 2].reshape(2, 4, 4, 256, 256, 4)
    images = images.transpose(0, 1, 3, 2, 4, 5).reshape(2, 1024, 1024, 4)
    return torch.from_numpy(images).permute(0, 3, 1, 2).cuda().float() / 255


@torch.no_grad()
def verify(path: Path, source: torch.Tensor) -> None:
    """Compare full and standalone decoding of [2,4,1024,1024] straight FP32 unit-scale crops."""
    model = SteppeRGBAVAE(path)
    standalone = None
    if model.preset != "teacher":
        decoder = path.with_name(path.name.replace("steppe_rgba_", "steppe_rgba_decoder_", 1))
        standalone = SteppeRGBADecoder(decoder)
    for height, width in SHAPES:
        pixels = source[..., :height, :width]
        raw = model.encode_raw(pixels)
        if tuple(raw.shape) != (2, 48, 1, height // 8, width // 8):
            raise ValueError(f"Unexpected code shape {raw.shape}")
        target = model.decode_raw(raw)
        if target.shape != pixels.shape or not target.isfinite().all():
            raise ValueError("Invalid RGBA output")
        if target[:, 3:].min() < 0 or target[:, 3:].max() > 1:
            raise ValueError("Invalid opacity range")
        standardized = model.encode(pixels)
        decoded = model.decode(standardized)
        torch.testing.assert_close(decoded, target, atol=0, rtol=0)
        if standalone is not None:
            torch.testing.assert_close(standalone.decode_raw(raw), target, atol=0, rtol=0)
            torch.testing.assert_close(standalone.decode(standardized), target, atol=0, rtol=0)
        modified = pixels.clone()
        modified[:, 3:] = 1
        opaque = model.encode_raw(modified)
        torch.testing.assert_close(model.with_opaque_alpha(raw[:, :32]), opaque, atol=0, rtol=0)
        modified[:, :3] = 1 - pixels[:, :3]
        modified[:, 3:] = pixels[:, 3:]
        torch.testing.assert_close(model.encode_raw(modified)[:, 32:], raw[:, 32:], atol=0, rtol=0)
        tiled = model.decode_tiled(model.encode_tiled(pixels, 384), 384)
        delta = (decoded - tiled).abs()
        rms = float(delta.square().mean().sqrt())
        print(model.preset, height, width, "rms", rms, "peak", float(delta.max()), flush=True)
        if not torch.isfinite(tiled).all() or rms > 0.01:
            raise ValueError("Invalid tiled reconstruction")
    print("Passed", model.preset, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundles", nargs="+", help="Full VAE filenames under outputs/exports")
    args = parser.parse_args()
    rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("LOCAL_WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    source = examples()
    for name in args.bundles[rank::world]:
        verify(EXPORTS_DIRECTORY / name, source)


if __name__ == "__main__":
    main()
