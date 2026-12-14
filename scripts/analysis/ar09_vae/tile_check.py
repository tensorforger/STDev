"""Measure cropped versus full-frame inference in isolation for each side of an AR09 VAE."""

import argparse
import json

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_CACHE_DIRECTORY, RESEARCH_DIRECTORY


def compare(original: torch.Tensor, tile: torch.Tensor) -> dict[str, float]:
    """Equal-shape float32 latent or RGB cores [B,C,...,H,W], in raw units."""
    difference = original - tile
    return dict(
        maximum=difference.abs().max().item(),
        rms=difference.square().mean().sqrt().item(),
        changed=(difference != 0).float().mean().item(),
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--halo", type=int, nargs="+", default=[0, 64, 128, 192, 256, 320])
    parser.add_argument(
        "--fixed-shape",
        action="store_true",
        help="Replace pixels outside each tile to keep CUDA shapes fixed",
    )
    args = parser.parse_args()
    cache = np.load(BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r")
    images = torch.from_numpy(cache[[11, 333]]).cuda().permute(0, 3, 1, 2).float() / 255
    destination = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae"
    destination.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
        model = run.load(False)
        assert not hasattr(model, "sampler")
        source = model.encode(images)
        full = model.decode(source)
        result = {}
        for halo in args.halo:
            assert halo % 64 == 0 and 0 <= halo < 384
            margin = 384 - halo
            pixels = images[..., margin : 1024 - margin, margin : 1024 - margin]
            latents = source[..., margin // 8 : 128 - margin // 8, margin // 8 : 128 - margin // 8]
            if args.fixed_shape:
                padded_pixels = torch.zeros_like(images)
                padded_latents = torch.zeros_like(source)
                padded_pixels[..., margin : 1024 - margin, margin : 1024 - margin] = pixels
                padded_latents[
                    ..., margin // 8 : 128 - margin // 8, margin // 8 : 128 - margin // 8
                ] = latents
                enc = model.encode(padded_pixels)
                dec = model.decode(padded_latents)
                offset = 384
            else:
                enc = model.encode(pixels.contiguous(memory_format=torch.channels_last))
                layout = (
                    torch.channels_last
                    if source[:, :, 0].is_contiguous(memory_format=torch.channels_last)
                    else torch.contiguous_format
                )
                dec = model.decode(latents[:, :, 0].contiguous(memory_format=layout).unsqueeze(2))
                offset = halo
            start = offset // 8
            result[halo] = dict(
                encode=compare(
                    source[..., 48:80, 48:80], enc[..., start : start + 32, start : start + 32]
                ),
                decode=compare(
                    full[..., 384:640, 384:640],
                    dec[..., offset : offset + 256, offset : offset + 256],
                ),
            )
            print(name, halo, *(round(data["rms"], 8) for data in result[halo].values()))
        mode = "fixed" if args.fixed_shape else "crop"
        (destination / f"tile_{name}_{mode}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
