"""Evaluate live previews with pixel averaging folded into a trained subpixel decoder."""

import argparse
import copy
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from stdev.benchmark.profiling import measure_latency, measure_peak_memory
from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, ROOT, verify
from distill_preview import BATCH, CACHE, STAGES, area_error, positions
from response_controls import read, write_json

OUT = ROOT / "direct"


def tail_index(decoder: nn.Sequential) -> int:
    """Locate the terminal RGB shuffle, accounting for an optional auxiliary projection."""
    end = 9 if hasattr(decoder, "condition") else len(decoder) - 1
    assert isinstance(decoder[end], nn.PixelShuffle)
    assert not hasattr(decoder, "refine")
    return end


def collapse(decoder: nn.Sequential, factor: int) -> nn.Sequential:
    """Average adjacent subpixel rows and columns in the last projection before clipping RGB."""
    index = tail_index(decoder)
    head, shuffle = decoder[index - 1], decoder[index]
    assert isinstance(head, nn.Conv2d) and isinstance(shuffle, nn.PixelShuffle)
    side = shuffle.upscale_factor
    assert head.groups == 1 and head.out_channels == 3 * side**2 and head.bias is not None
    assert side % factor == 0 and factor >= 1
    reduced = side // factor
    channels = 3 * reduced**2
    new = nn.Conv2d(
        head.in_channels,
        channels,
        head.kernel_size,
        stride=head.stride,
        padding=head.padding,
        dilation=head.dilation,
        device=head.weight.device,
        dtype=head.weight.dtype,
        padding_mode=head.padding_mode,
    )
    with torch.no_grad():
        for source, target in ((head.weight, new.weight), (head.bias, new.bias)):
            entries = source.reshape(3, reduced, factor, reduced, factor, *source.shape[1:])
            target.copy_(entries.mean((2, 4)).reshape_as(target))
    direct = copy.deepcopy(decoder)
    direct[index - 1] = new
    direct[index] = nn.PixelShuffle(reduced)
    return direct


def construct(name: str, smoke: bool) -> nn.Sequential:
    """Verify exact averaging in FP64 on an odd grid before any low-precision conversion."""
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
    model = run.build()
    state = torch.load(
        run.directory(smoke) / "checkpoints" / "model.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    model.load_state_dict(state, strict=True)
    sequence = model.decoder.eval().requires_grad_(False)
    assert isinstance(sequence, nn.Sequential)
    tail_index(sequence)
    decoder = copy.deepcopy(sequence).double()
    codes = torch.randn(
        1, 32, 13, 19, dtype=torch.float64, generator=torch.Generator().manual_seed(39155)
    )
    output = decoder(codes)
    assert output.shape == (1, 3, 104, 152)
    for factor in (2, 4):
        if factor > sequence[tail_index(sequence)].upscale_factor:
            continue
        compact = collapse(decoder, factor)
        torch.testing.assert_close(
            compact(codes), functional.avg_pool2d(output, factor), rtol=1e-10, atol=1e-10
        )
    return sequence


def timing(fn: Callable[[], torch.Tensor]) -> dict:
    """Measure peak activations and median of five passes of 25 synchronized calls."""
    rows = [measure_latency(fn, 6, 25) for _ in range(5)]
    return dict(
        mean=statistics.median(r["mean"] for r in rows),
        p95=statistics.median(r["p95"] for r in rows),
        peak_mb=measure_peak_memory(fn),
        passes=rows,
    )


@torch.no_grad()
def profile(decoder: nn.Module, example: torch.Tensor, factor: int) -> dict:
    """Time one FP32 [1,32,h,w] input through a raw decoder and through CPU-ready RGB8."""

    def rgb() -> torch.Tensor:
        """Raw bf16 decoder output converted to unclipped FP32 [1,3,H,W] in unit coordinates."""
        return (decoder(example.bfloat16()).float() + 1) * 0.5

    def transfer() -> torch.Tensor:
        """Full temporary or compact result to CPU uint8 [1,H,W,3] with 256² for the 1024² case."""
        pixels = rgb().clamp(0, 1)
        if factor > 1:
            pixels = functional.avg_pool2d(pixels, factor)
        return pixels.mul(255).round().byte().permute(0, 2, 3, 1).contiguous().cpu()

    return dict(raw=timing(rgb), transfer=timing(transfer))


@torch.no_grad()
def evaluate(name: str, smoke: bool) -> None:
    original = construct(name, False)
    print("verified odd shapes in FP64", name, flush=True)
    identity = verify(name)
    settings = read(CACHE / "manifest.json")
    assert settings["teacher"] == verify(BASE) and settings["indices"] == positions()
    compact_factor = min(4, original[tail_index(original)].upscale_factor)
    assert compact_factor in (2, 4)
    networks = {1: original, compact_factor: collapse(original, compact_factor)}
    for student in networks.values():
        student.to(
            device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
        ).eval().requires_grad_(False)
    results = {}
    timings = {}
    rows = BATCH if smoke else len(positions())
    for stage in STAGES[:1] if smoke else STAGES:
        source, reference = [
            torch.from_numpy(np.load(CACHE / f"{stage:02d}_{t}.npy", mmap_mode="c")[:rows])
            for t in ("codes", "rgb")
        ]
        if stage == 1:
            for side in (1024,) if smoke else (1024, 2048, 4096):
                if side == 1024:
                    sample = source[:1].cuda()
                else:
                    sample = source[:1].cuda().repeat(1, 1, side // 1024, side // 1024)
                timings[str(side)] = {
                    f"factor_{k}": profile(net, sample, 4 // k) for k, net in networks.items()
                }
                print(
                    name,
                    side,
                    [
                        (r["raw"]["mean"], r["transfer"]["mean"], r["transfer"]["peak_mb"])
                        for r in timings[str(side)].values()
                    ],
                    flush=True,
                )
        predictions = []
        errors = []
        scores = []
        conventional = []
        for start in range(0, rows, BATCH):
            codes_in = source[start : start + BATCH].cuda().bfloat16()
            truth = functional.avg_pool2d(
                reference[start : start + BATCH].cuda().permute(0, 3, 1, 2).float(), 4
            )
            small = (networks[compact_factor](codes_in).float() + 1).mul(0.5).clamp(0, 1)
            if compact_factor < 4:
                small = functional.avg_pool2d(small, 4 // compact_factor)
            direct = small.mul(255).round()
            output = (networks[1](codes_in).float() + 1).mul(0.5).clamp(0, 1)
            normal = functional.avg_pool2d(output, 4).mul(255).round()
            assert direct.shape == truth.shape == normal.shape and torch.isfinite(direct).all()
            errors.extend((direct - normal).square().mean((1, 2, 3)).tolist())
            scores.extend(area_error(direct, truth, 1))
            conventional.extend(area_error(normal, truth, 1))
            predictions.append(direct.permute(0, 2, 3, 1).byte().cpu())
        results[str(stage)] = dict(direct=scores, full=conventional, mse=errors)
        print(
            name,
            stage,
            float(np.mean(scores)),
            float(np.mean(conventional)),
            float(np.sqrt(np.mean(errors))),
            flush=True,
        )
        if not smoke:
            path = OUT / name
            path.mkdir(parents=True, exist_ok=True)
            np.save(path / f"{stage:02d}.npy", predictions[0][:4].numpy())
    if not smoke:
        write_json(
            OUT / name / "metrics.json",
            dict(
                stages=results,
                evidence=identity,
                profile=timings,
                parameters={
                    f"factor_{k}": sum(p.numel() for p in net.parameters())
                    for k, net in networks.items()
                },
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name in args.models:
        if args.check:
            sequence = construct(name, args.smoke)
            print(
                name,
                [
                    sum(p.numel() for p in collapse(sequence, scale).parameters())
                    for scale in (1, 2, 4)
                    if scale <= sequence[tail_index(sequence)].upscale_factor
                ],
            )
        else:
            evaluate(name, args.smoke)


if __name__ == "__main__":
    main()
