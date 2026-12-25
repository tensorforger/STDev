"""Follow the same city center through four successive public one-step enlargements."""

import argparse
import gc
import hashlib
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deployment import (
    AXIS,
    COMMIT,
    OUTPUT,
    RELEASE,
    PublicPipe,
    TranslateSettings,
    UpscaleSettings,
    filename,
    public,
    sha256,
    write,
)

ZOOM = OUTPUT / "zoom"
SIDES = (1, 2, 4, 8, 16)


def center(image: Tensor, side: int) -> Tensor:
    """Take the centered square of side s from [B,C,H,H] without changing any values."""
    size = image.shape[-1]
    if image.ndim != 4 or size != image.shape[-2] or size < side or (size - side) % 2:
        raise ValueError((image.shape, side))
    start = (size - side) // 2
    return image[..., start : start + side, start : start + side].contiguous()


def save(path: Path, image: Tensor) -> None:
    """Lossless byte conversion of [1,3,1024,1024] RGB with values in [0,1]."""
    if image.shape != (1, 3, 1024, 1024) or not torch.isfinite(image).all():
        raise ValueError(image.shape)
    pixels = image[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
    if not cv2.imwrite(str(path), pixels[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(path)


def measure(image: Tensor, reference: Tensor, previous: Tensor | None, factor: int) -> dict:
    """Consistency diagnostics in byte units on [1,3,1024,1024] RGB crops in [0,1]."""
    original = center(reference, 1024 // factor)
    projected = functional.avg_pool2d(image, factor)
    drift = (projected - original) * 255
    texture = image - functional.avg_pool2d(image, 3, 1, 1, count_include_pad=False)
    result = {
        "input_rms": float(drift.square().mean().sqrt()),
        "input_bias": [float(v) for v in drift.mean((0, 2, 3))],
        "detail_rms": float(texture.square().mean().sqrt() * 255),
        "clipped": float(((image <= 0) | (image >= 1)).float().mean()),
    }
    if previous is not None:
        change = functional.avg_pool2d(image, 2) - center(previous, 512)
        result["previous_rms"] = float(change.square().mean().sqrt() * 255)
    return result


def sequence(
    pipe: PublicPipe,
    codes: Tensor,
    seeds: list[int],
    context: int,
    *,
    first_pass: PublicPipe | None = None,
) -> Iterator[tuple[int, int, Tensor]]:
    """Public CPU BCHW codes at 1024² to factor, retained side and CUDA unit RGB [1,3,1024,1024]."""
    stride = 1024 // codes.shape[-1]
    if stride not in (8, 16) or codes.shape[-1] * stride != 1024 or len(seeds) != 4:
        raise ValueError((codes.shape, len(seeds)))
    for i, factor in enumerate(SIDES):
        if i:
            codes = center(codes, min(codes.shape[-1], context // stride))
            before = codes.shape[-1]
            stage = first_pass if i == 1 and first_pass is not None else pipe
            codes = stage.upscaler.upscale(
                codes, UpscaleSettings(seed=seeds[i - 1], hff=-1.0, guidance=1.0)
            )
            if codes.shape[-1] != 2 * before or not torch.isfinite(codes).all():
                raise ValueError((factor, codes.shape))
        decode = center(codes, min(2048 // stride, codes.shape[-1]))
        output = center(pipe.decode(decode), 1024).clamp(0, 1)
        if not torch.isfinite(output).all():
            raise FloatingPointError(factor)
        yield factor, codes.shape[-1] * stride, output


@torch.inference_mode()
def render(args: argparse.Namespace, spec: str) -> None:
    """Translate once. Keep an uncropped latent margin around the requested central output."""
    label, kind, size = spec.split(":")
    if not re.fullmatch("[a-zA-Z0-9_-]+", label) or kind not in (
        "candidate",
        "control",
        "native",
        "upscaler",
    ):
        raise ValueError(spec)
    folder = ZOOM / args.source / f"{args.index:04d}" / label
    folder.mkdir(parents=True, exist_ok=True)
    means = np.load(filename(AXIS, args.source, 1024), mmap_mode="r")
    pixels = np.load(AXIS / "rgb.npy", mmap_mode="r")
    rgb = torch.tensor(pixels[args.index], device="cuda").permute(2, 0, 1)[None].float() / 255
    save(folder.parent / "input.png", rgb)
    codes = public(args.source, torch.tensor(means[args.index : args.index + 1]))
    pipe = PublicPipe(args.source, int(size), 1, 16, kind, args.release)
    if pipe.translator is not None:
        codes = pipe.translator.translate(codes, TranslateSettings(seed=917))
    stride = 1024 // codes.shape[-1]
    if stride not in (8, 16) or codes.shape[-1] * stride != 1024:
        raise ValueError(codes.shape)
    seeds = [args.index + 100000 * i + args.offset for i in range(4)]
    manifest = (
        json.loads((args.release / "manifest.json").read_text())
        if kind in ("candidate", "upscaler")
        else {}
    )
    identity = dict(
        source=args.source,
        index=args.index,
        spec=spec,
        context=args.context,
        seeds=seeds,
        guidance=1.0,
        hff=-1.0,
        translator_seed=917,
        stride=stride,
        revision=COMMIT,
        files=pipe.files,
        rgb_sha256=hashlib.sha256(pixels[args.index]).hexdigest(),
        code_sha256=hashlib.sha256(means[args.index]).hexdigest(),
        models={
            key: record["run"]
            for key, record in manifest.get("models", {}).items()
            if key == f"ay_{size}" or (kind == "candidate" and key == f"{args.source}_1")
        },
    )
    path = folder / "scores.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["identity"] != identity:
            raise FileExistsError(folder)
        for name, digest in old["hashes"].items():
            if sha256(folder / name) != digest:
                raise ValueError(name)
        return
    previous = None
    scores = {}
    hashes = {}
    torch.cuda.reset_peak_memory_stats()
    for factor, extent, output in sequence(pipe, codes, seeds, args.context):
        name = f"{factor}x.png"
        save(folder / name, output)
        hashes[name] = sha256(folder / name)
        scores[str(factor)] = dict(
            pixels_per_side=1024 * factor,
            retained_extent=extent,
            **measure(output, rgb, previous, factor),
        )
        previous = output
        print(label, factor, scores[str(factor)], flush=True)
    write(
        path,
        dict(
            identity=identity,
            scores=scores,
            hashes=hashes,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("flux2", "h3image"), default="flux2")
    parser.add_argument("--index", type=int, default=720)
    parser.add_argument("--cases", nargs="+", required=True, help="label:kind:size")
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--context", type=int, choices=(1024, 2048, 3072), default=2048)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < 1000:
        parser.error("Expected an Axis row in [0, 1000)")
    cv2.setNumThreads(1)
    for case in args.cases:
        render(args, case)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
