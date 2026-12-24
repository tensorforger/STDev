"""Compare global descriptors and RGB across image layouts before scoring Low on the full set."""

import argparse
import os
from pathlib import Path

import torch

from stdev.pipelines.taiga.direct import SPACES, Descriptor, LatentSpace
from stdev.pipelines.taiga.fused_context import project
from stdev.vaes.taiga import TaigaDecoder


@torch.inference_mode()
def descriptor(space: LatentSpace, device: str, dtype: torch.dtype) -> None:
    """Check packing exactly and the spatial reduction against the frozen eager descriptor."""
    model = Descriptor(space, 128, 128).eval().requires_grad_(False).to(device, dtype)
    sizes = [(8, 8), (10, 18), (12, 14)]
    if device == "cuda":
        sizes.extend([(608 // space.stride, 720 // space.stride), (1024 // space.stride,) * 2])
    tolerance = 0.0003 if device == "cpu" else 0.0025
    for height, width in sizes:
        codes = torch.randn(2, space.channels, height, width, device=device)
        codes = codes.to(dtype).float() if device == "cpu" else codes
        reference = codes.to(dtype=dtype, memory_format=torch.channels_last)
        packed, affine = project(codes, model)
        torch.testing.assert_close(packed, reference, atol=0, rtol=0, check_stride=True)
        original = model(reference)
        torch.testing.assert_close(affine, original, rtol=0.005, atol=tolerance)
        difference = (affine.float() - original.float()).abs()
        print(space.name, height, width, "affine max", difference.max().item())
    for invalid in [codes.transpose(2, 3), codes.to(dtype), codes[:, :-1].contiguous()]:
        try:
            project(invalid, model)
        except ValueError:
            continue
        raise AssertionError("Invalid native input accepted")


@torch.inference_mode()
def graph(path: Path, rgb: bool = False) -> None:
    """Check packaged Low on rectangular images and verify that prior results remain independent."""
    decoder = TaigaDecoder(path)
    if decoder.effort != "low":
        raise ValueError(path)
    for height, width in ((1024, 1024), (608, 720), (944, 512)):
        codes = torch.randn(
            5,
            decoder.channels,
            height // decoder.stride,
            width // decoder.stride,
            device=decoder.device,
        )
        example = codes[:1]
        reference = decoder.capture(example, optimized=True)
        fused = decoder.capture(example, optimized=True, fused_context=True, fused_rgb=rgb)
        fast = decoder.accelerated()
        original = fast.model.output
        reused = fast.capture(example, fused_context=True, fused_rgb=rgb)
        if original is not fast.model.output:
            raise ValueError("Capturing modified the original decoder")
        tensors = []
        errors = []
        for row in codes.split(1):
            result = fused(row)
            torch.testing.assert_close(result, reused(row), atol=0, rtol=0)
            delta = (result - reference(row)) * 255.0
            errors.append(torch.stack((delta.square().mean(), delta.abs().max())))
            tensors.append(result)
        for row, previous in zip(codes.split(1), tensors, strict=True):
            repeat = fused(row)
            assert previous.data_ptr() != repeat.data_ptr()
            torch.testing.assert_close(previous, repeat, atol=0, rtol=0)
        levels = torch.stack(errors)
        rms = levels[:, 0].mean().sqrt().item()
        maximum = levels[:, 1].amax().item()
        if not torch.isfinite(levels).all() or rms > 0.5:
            raise ValueError((rms, maximum))
        print(path.name, height, width, "RGB RMS and max", rms, maximum)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--fused-rgb", action="store_true")
    parser.add_argument("packages", nargs="*", type=Path)
    args = parser.parse_args()
    if args.cpu and (os.getenv("TRITON_INTERPRET") != "1" or args.packages):
        parser.error("CPU mode uses TRITON_INTERPRET=1 without packages")
    torch.manual_seed(1115)
    for space in (*SPACES.values(), LatentSpace("custom", 4, 16), LatentSpace("custom", 16, 8)):
        descriptor(
            space, "cpu" if args.cpu else "cuda", torch.float16 if args.cpu else torch.bfloat16
        )
    for path in args.packages:
        graph(path, args.fused_rgb)


if __name__ == "__main__":
    main()
