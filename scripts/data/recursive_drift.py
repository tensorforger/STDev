"""Generate latent perturbations after subtracting the part a native round trip can recover."""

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

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from inputs import TRAIN, Native, filename

STRENGTH = {"h3image": 0.085, "flux2": 0.28, "wan21": 0.14}


def deviation(value: Tensor) -> Tensor:
    """Normalized BCHW latents or RGB differences to RMS [B,1,1,1] per sample."""
    return value.float().square().mean((1, 2, 3), keepdim=True).sqrt()


def noise(codes: Tensor, strength: float, generator: torch.Generator) -> Tensor:
    """Blend independent, smooth and channel shifts in normalized [B,C,h,w] latent space."""
    options = {"device": codes.device, "generator": generator}
    batch, channels, height, width = codes.shape
    fine = torch.randn(codes.shape, **options)
    local = torch.randn(batch, channels, max(2, height // 5), max(2, width // 5), **options)
    medium = functional.interpolate(local, (height, width), mode="bicubic", align_corners=False)
    bias = torch.randn(batch, channels, 1, 1, **options)
    direction = 0.54 * fine + medium + 0.26 * bias
    level = strength * (0.33 + torch.rand(batch, 1, 1, 1, **options))
    return direction * level / deviation(direction).clamp_min(1e-5)


@torch.inference_mode()
def generate(
    codec: Native, codes: Tensor, generator: torch.Generator, probe: bool
) -> tuple[Tensor, dict[str, Tensor]]:
    """Clean [B,C,h,w] native means to shifted codes and per-image diagnostic vectors."""
    delta = noise(codes, STRENGTH[codec.name], generator)
    original = codec.decode(codes).clamp(0, 1)
    direct = codec.decode(codes + delta).clamp(0, 1)
    recovered = codec.encode(direct).float() - codec.encode(original).float()
    remainder = delta - recovered
    scale = (deviation(delta) / deviation(remainder).clamp_min(1e-6)).clamp(max=1.7)
    output = codes + remainder * scale
    metrics = {
        "raw_latent": deviation(delta),
        "residual_latent": deviation(output - codes),
        "raw_levels": deviation(direct - original) * 255,
    }
    if probe:
        pixels = codec.decode(output).clamp(0, 1)
        metrics["residual_levels"] = deviation(pixels - original) * 255
        projected = codec.encode(pixels).float()
        metrics["projected_latent"] = deviation(output - projected)
        metrics["projected_levels"] = deviation(codec.decode(projected).clamp(0, 1) - pixels) * 255
    return output, {k: v.flatten().cpu() for k, v in metrics.items()}


def quantiles(samples: list[dict[str, Tensor]]) -> dict[str, list[float]]:
    """Reduce diagnostic vectors [B] to per-metric percentiles over the sampled training rows."""
    return {
        key: torch.cat([x[key] for x in samples if key in x])
        .quantile(torch.tensor([0.1, 0.5, 0.9]))
        .tolist()
        for key in samples[0]
    }


def write(path: Path, payload: dict) -> None:
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def prepare(codec: Native, side: int, batch: int, limit: int, smoke: bool) -> None:
    """Apply a fixed perturbation per training row. No evaluation inputs are read."""
    shape = side // 2
    source = filename(TRAIN, f"{codec.name}_{side}", shape)
    destination = filename(TRAIN, f"drift_{codec.name}_{side}", shape)
    values = np.load(source, mmap_mode="r")[:limit]
    if len(values) != limit or values.dtype != np.float16:
        raise ValueError(source)
    seed = 183441 + side
    info = dict(
        source=source.name,
        count=limit,
        batch=batch,
        seed=seed,
        sigma=STRENGTH[codec.name],
        source_sha256=hashlib.sha256(values).hexdigest(),
    )
    if not smoke and destination.exists():
        record = json.loads(destination.with_suffix(".json").read_text())
        if any(record[k] != v for k, v in info.items()):
            raise FileExistsError(destination)
        return
    generator = torch.Generator(device="cuda").manual_seed(seed)
    start = time.monotonic()
    if not smoke:
        pending = destination.with_suffix(".pending")
        buffer = np.lib.format.open_memmap(pending, "w+", np.float16, values.shape)
    rows = []
    for i in range(0, len(values), batch):
        codes = torch.tensor(values[i : i + batch], device="cuda", dtype=torch.float32)
        shifted, metrics = generate(codec, codes, generator, i < 64)
        rows.append(metrics)
        half = shifted.half().cpu().numpy()
        if not np.isfinite(half).all():
            raise ValueError((source, i))
        if not smoke:
            buffer[i : i + batch] = half
    info.update(
        quantiles=quantiles(rows),
        probe_count=min(limit, ((64 + batch - 1) // batch) * batch),
        seconds=time.monotonic() - start,
    )
    if not smoke:
        buffer.flush()
        info.update(sha256=hashlib.sha256(buffer).hexdigest())
        write(destination.with_suffix(".json"), info)
        pending.replace(destination)
    print(
        source.name,
        "median",
        {k: round(v[1], 5) for k, v in info["quantiles"].items()},
        info["seconds"],
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", choices=STRENGTH, required=True)
    parser.add_argument(
        "--sizes", nargs="+", choices=(512, 768, 1024), type=int, default=(1024, 768, 512)
    )
    parser.add_argument("--limit", type=int, default=1536)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for name in args.sources:
        model = Native(name, training_cache=True)
        for side in args.sizes:
            count = args.limit if side == 1024 else args.limit // 2
            prepare(model, side, args.batch, min(32, count) if args.smoke else count, args.smoke)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
