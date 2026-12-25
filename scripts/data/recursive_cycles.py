"""Re-encode native decoder artifacts with a matched clean target, keeping all evaluation data separate."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "research/ar13_recursive"))
from inputs import ALL, AXIS, HOLDOUT, TRAIN, Native, filename


def perturb(codes: Tensor, generator: torch.Generator, profile: str) -> Tensor:
    """Native normalized [B,C,h,w] to perturbed codes of equal shape and FP32 precision."""
    batch, channels, height, width = codes.shape
    options = dict(device=codes.device, generator=generator)
    independent = torch.randn(codes.shape, **options)
    tiled = torch.randn(batch, channels, height // 4, width // 4, **options)
    tiled = functional.interpolate(tiled, (height, width), mode="nearest")
    if profile == "cycle":
        return codes
    if profile == "noisy":
        return codes + 0.16 * independent
    if profile == "double":
        return codes + 0.08 * independent + 0.075 * tiled
    if profile != "mixture":
        raise ValueError(profile)
    strength = torch.rand(batch, 1, 1, 1, **options)
    strength = ((strength - 0.18).clamp_min(0) / 0.82).square() * 0.34
    mix = torch.rand(batch, 1, 1, 1, **options) * 0.6
    return codes + strength * ((1 - mix.square()).sqrt() * independent + mix * tiled)


@torch.no_grad()
def round_trip(codec: Native, codes: Tensor, profile: str, generator: torch.Generator) -> Tensor:
    """Perturb, decode and re-encode native [B,C,h,w] means once or twice. No benchmark gradients."""
    noisy = perturb(codes, generator, profile)
    pixels = codec.decode(noisy).clamp(0, 1)
    if profile == "mixture":
        gain = (torch.rand(len(codes), 1, 1, 1, generator=generator, device="cuda") - 0.35) * 0.85
        smooth = functional.avg_pool2d(functional.pad(pixels, [1] * 4, "reflect"), 3, 1)
        pixels = (pixels + gain * (pixels - smooth)).clamp(0, 1)
    if profile == "double":
        pixels = codec.decode(codec.encode(pixels)).clamp(0, 1)
    return codec.encode(pixels)


def simulate(
    codec: Native, original: Path, path: Path, profile: str, batch: int, count: int, seed: int
) -> None:
    """Store deterministic training or stress-test codes alongside their matching clean input."""
    if path.exists():
        metadata = json.loads(path.with_suffix(".json").read_text())
        if (metadata["profile"], metadata["count"], metadata["seed"], metadata["batch"]) != (
            profile,
            count,
            seed,
            batch,
        ):
            raise FileExistsError(path)
        return
    means = np.load(original, mmap_mode="r")[:count]
    if len(means) != count or original.parent != path.parent:
        raise ValueError((original, path))
    generator = torch.Generator(device="cuda").manual_seed(seed)
    start = time.monotonic()
    output = np.lib.format.open_memmap(path.with_suffix(".pending"), "w+", np.float16, means.shape)
    errors = []
    for i in range(0, count, batch):
        raw = torch.tensor(means[i : i + batch], device="cuda", dtype=torch.float32)
        replay = round_trip(codec, raw, profile, generator)
        errors.append((raw - replay).square().mean((1, 2, 3)).sqrt().cpu())
        result = replay.half().cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError((path, i))
        output[i : i + batch] = result
    output.flush()
    report = dict(
        source=original.name,
        sha256=hashlib.sha256(means).hexdigest(),
        count=count,
        seed=seed,
        batch=batch,
        profile=profile,
        change_rms=torch.cat(errors).mean().item(),
        seconds=time.monotonic() - start,
    )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    path.with_suffix(".pending").replace(path)
    print(path, report, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", choices=ALL[:-1], required=True)
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=("cycle", "noisy", "double", "mixture"),
        default=("noisy", "mixture"),
    )
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--sizes", nargs="+", type=int, default=(1024, 768, 512))
    parser.add_argument("--limit", type=int, default=3072)
    parser.add_argument("--test-sides", nargs="+", type=int, choices=(512, 256), default=(512,))
    args = parser.parse_args()
    dataset = HOLDOUT if args.holdout else AXIS
    for name in args.sources:
        codec = Native(name, training_cache=True)
        reference = None
        for profile in args.profiles:
            if profile == "mixture":
                for side in args.sizes:
                    size = side // 2
                    count = min(args.limit, 3072 if side == 1024 else 1536)
                    simulate(
                        codec,
                        filename(TRAIN, f"{name}_{side}", size),
                        filename(TRAIN, f"cycled_{name}_{side}", size),
                        profile,
                        args.batch,
                        count,
                        13031 + side,
                    )
            else:
                if name == "h3image" and reference is None:
                    reference = Native(name)
                for side in args.test_sides:
                    simulate(
                        reference or codec,
                        filename(dataset, name, side),
                        filename(dataset, name, side, "_" + profile),
                        profile,
                        args.batch,
                        1000,
                        13091 if args.holdout else 13097,
                    )
        del codec, reference
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
