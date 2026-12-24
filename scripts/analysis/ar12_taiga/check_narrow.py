"""Measure both subpixel layers of a narrow preview on screened training frames before tuning."""

import argparse
import copy
import json
import random
import statistics
import sys
from pathlib import Path

import torch
from torch import Tensor, nn

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.taiga.fused_context import ContextPreview
from stdev.pipelines.taiga.fused_preview import FusedPreview
from stdev.pipelines.taiga.fused_rgb import Configuration, Output
from stdev.pipelines.taiga.replay import CudaDecoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_compact import PHASE, inputs, load_run, timing
from emit_shapes import middle, narrowed


def label(config: Configuration) -> str:
    return "_".join(str(int(v)) for v in vars(config).values())


def variants(
    renderer: FusedPreview, example: Tensor, rgb: Configuration, hidden: list[Configuration]
) -> dict[str, CudaDecoder]:
    """Build one independent prefix graph per 2× implementation for FP32 [1,C,h,w] native means."""
    results = {}
    for config in [None, *hidden]:
        model = copy.deepcopy(renderer)
        output = Output(model.output, rgb)
        model.output = nn.Identity()
        if config is not None:
            model.middle = Output(model.middle, config)
        name = "original" if config is None else label(config)
        results[name] = CudaDecoder(ContextPreview(model), example, final_projection=output)
    return results


def measure(
    frames: Tensor,
    baseline: CudaDecoder,
    methods: dict[str, CudaDecoder],
    blocks: int,
) -> dict[str, dict]:
    """Paired latency and byte errors over [37,C,h,w] FP32 training means with synchronized calls."""
    errors = {name: [] for name in methods}
    times = {name: [] for name in methods}
    for frame in frames.split(1):
        codes = frame.cuda()
        reference = baseline(codes)
        for name, renderer in methods.items():
            diff = (renderer(codes) - reference).abs() * 255
            errors[name].append(
                torch.stack([diff.square().mean(), diff.amax(), (diff > 1).float().mean()])
            )
    rng = random.Random(7001)
    for _ in range(blocks):
        order = list(methods)
        rng.shuffle(order)
        for name in order:
            times[name].append(timing(methods[name], frames, False)["latency_ms"])
    results = {}
    for name in sorted(methods, key=lambda s: statistics.median(times[s])):
        values = torch.stack(errors[name])
        row = dict(
            median_ms=statistics.median(times[name]),
            times=times[name],
            rms=values[:, 0].mean().sqrt().item(),
            maximum=values[:, 1].max().item(),
            fraction=values[:, 2].mean().item(),
            pool_mib=methods[name].pool_bytes / 2**20,
        )
        if not torch.isfinite(values).all() or row["rms"] >= 0.2:
            raise ValueError((name, row))
        results[name] = row
        print(name, f"{row['median_ms']:.6f} ms, RMS {row['rms']:.5f}", flush=True)
    return results


@torch.inference_mode()
def check(number: int, blocks: int) -> None:
    """Time the prepared initialization with no fitting on the benchmark or on these timing frames."""
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "fusion"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"narrow_{number:04d}.json"
    if path.exists() or blocks < 1:
        raise ValueError((path, blocks))
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    frames = inputs(plan)
    model = (
        plan.build()
        .requires_grad_(False)
        .eval()
        .to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
    )
    renderer = FusedPreview(model)
    channels = renderer.middle.channels
    if not renderer.direct or renderer.output.scale != 4 or channels not in (16, 32, 64):
        raise ValueError(plan.network)
    example = frames[:1].cuda()
    baseline = CudaDecoder(ContextPreview(renderer), example)
    geometries = {label(cfg): cfg for cfg in narrowed(channels)}
    original = next(iter(geometries))
    methods = {}
    for name, config in geometries.items():
        methods[name] = variants(renderer, example, config, [])["original"]
    print(number, channels, "4× RGB", flush=True)
    outputs = measure(frames, baseline, methods, blocks)
    del methods
    best = next(iter(outputs))
    methods = variants(renderer, example, geometries[best], list(middle(channels)))
    print(number, channels, "2× SiLU", flush=True)
    hidden = measure(frames, baseline, methods, blocks)
    report = dict(
        number=number,
        parent=plan.initial,
        channels=channels,
        original=original,
        best=best,
        gpu=torch.cuda.get_device_name(),
        rgb=outputs,
        hidden=hidden,
    )
    with path.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    parser.add_argument("--blocks", type=int, default=7)
    args = parser.parse_args()
    torch.manual_seed(2187)
    check(args.number, args.blocks)
