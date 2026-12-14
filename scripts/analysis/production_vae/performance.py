"""Measure eager inference, opaque decoding, and aligned finite support on the same weights."""

from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.profiling import BYTES_PER_MEGABYTE, measure_latency, measure_peak_memory
from stdev.paths import BENCHMARK_CACHE_DIRECTORY
from stdev.pipelines.vae.layers import TEST
from stdev.pipelines.vae.selection import write_json
from stdev.vaes.steppe_rgba_vae import DECODER_HALOS, ENCODER_HALO, SteppeRGBAVAE


def examples() -> torch.Tensor:
    """Two held-out opaque photos and a native-layer mosaic as [3,4,1024,1024] CUDA FP32 in [0,1]."""
    axis = np.load(BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r")
    images = np.full((3, 1024, 1024, 4), 255, dtype=np.uint8)
    images[:2, :, :, :3] = axis[[350, 841]]
    layers = np.load(TEST / "rgba.npy", mmap_mode="r")
    chosen = layers[np.arange(16) * 61, np.arange(16) % 2]
    images[2] = chosen.reshape(4, 4, 256, 256, 4).transpose(0, 2, 1, 3, 4).reshape(1024, 1024, 4)
    return torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def speed(codec: SteppeRGBAVAE, root: Path) -> None:
    pixels = examples()[0:1].contiguous()
    latents = codec.encode_raw(pixels)
    restored = codec.decode_raw(latents)
    if not restored.isfinite().all() or restored.shape != pixels.shape:
        raise ValueError("Invalid bundle")
    operations = dict(
        encode=lambda: codec.encode_raw(pixels), decode=lambda: codec.decode_raw(latents)
    )
    weights = sum(p.numel() * p.element_size() for p in codec.parameters()) / BYTES_PER_MEGABYTE
    results = dict(
        device=torch.cuda.get_device_name(),
        weights_mib=weights,
        batch=1,
        height=1024,
        width=1024,
        precision=str(codec.dtype),
        warmup=3,
        iterations=10,
    )
    for name, function in operations.items():
        timing = measure_latency(function, 3, 10)
        results[name] = dict(
            mean_ms=timing["mean"],
            p95_ms=timing["p95"],
            peak_activation_mib=measure_peak_memory(function),
        )
    write_json(root / "speed.json", results)
    print("Speed", codec.preset, results, flush=True)


def difference(first: torch.Tensor, second: torch.Tensor) -> dict:
    """Paired [B,C,...,H,W] unit pixels or raw means to absolute peak and RMS difference."""
    delta = first.float() - second.float()
    if not delta.isfinite().all():
        raise ValueError("Nonfinite tile mismatch")
    return dict(maximum=float(delta.abs().max()), rms=float(delta.square().mean().sqrt()))


def mask(values: torch.Tensor, scale: int, halo: int) -> torch.Tensor:
    """Zero outside the required context of the central 32² latent core in [1,C,...,128s,128s]."""
    start, stop = (48 - halo) * scale, (80 + halo) * scale
    result = torch.zeros_like(values)
    result[..., start:stop, start:stop] = values[..., start:stop, start:stop]
    return result


@torch.no_grad()
def locality(codec: SteppeRGBAVAE, root: Path) -> None:
    halo = DECODER_HALOS[codec.preset]
    results = []
    for name, pixels in zip(("0350", "0841", "native_mosaic"), examples().split(1), strict=True):
        raw = codec.encode_raw(pixels)
        changed = codec.encode_raw(mask(pixels, 8, ENCODER_HALO))
        torch.testing.assert_close(
            changed[..., 48:80, 48:80], raw[..., 48:80, 48:80], atol=0, rtol=0
        )
        decoded = codec.decode_raw(raw)
        alternative = codec.decode_raw(mask(raw, 1, halo))
        torch.testing.assert_close(
            alternative[..., 384:640, 384:640], decoded[..., 384:640, 384:640], atol=0, rtol=0
        )
        standardized = codec.encode(pixels)
        full = codec.decode(standardized)
        tiled = codec.decode_tiled(standardized, 512)
        record = dict(
            name=name,
            encoded=difference(standardized, codec.encode_tiled(pixels, 512)),
            rgb=difference(full[:, :3], tiled[:, :3]),
            alpha=difference(full[:, 3:], tiled[:, 3:]),
            normalization=difference(decoded, full),
        )
        results.append(record)
        print("Tiles", name, record, flush=True)
    write_json(
        root / "locality.json",
        dict(
            core_pixels=512,
            encoder_halo=ENCODER_HALO,
            decoder_halo=halo,
            halo_units="latent cells",
            same_shape_exact=True,
            results=results,
        ),
    )
