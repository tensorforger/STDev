"""Validate depth reduction, then screen optional graph timings on training images."""

import argparse
import json
import sys
from dataclasses import replace

import numpy as np
import torch
from torch import Tensor

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.taiga.replay import CudaDecoder

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
from benchmark import timing
from compact_v1 import Adapted, filename
from interface import Plan
from photos import TAIGA

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name


def inputs(plan: Plan) -> Tensor:
    """Select normalized FP32 [37,C,h,w] native means outside the first 576 calibration entries."""
    subset = json.loads((TAIGA / "index.json").read_text())[576:613]
    if len(subset) != 37 or {s for s, _ in subset} != {0}:
        raise ValueError("Use the first shard")
    means = np.load(TAIGA / f"{plan.source}_000.npy", mmap_mode="r")
    return torch.from_numpy(means[[i for _, i in subset]]).float()


@torch.inference_mode()
def screen(model: Adapted, frames: Tensor) -> dict:
    """Time steady-state fused graph rendering on [37,C,h,w] means. Exclude these from Axis results."""
    from stdev.pipelines.taiga.preview import FastPreview

    model = (
        model.eval()
        .requires_grad_(False)
        .to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
    )
    example = frames[:1].cuda()
    reference = model.decode(example)
    preview = FastPreview(model)
    graph = CudaDecoder(preview, example)
    prediction = graph(example)
    error = (prediction - reference).float().square().mean().sqrt().item() * 255
    if error >= 0.2:
        raise ValueError(f"Fused mismatch {error}")
    measured = [timing(graph, frames, False)["latency_ms"] for _ in range(3)]
    return dict(
        rms=error,
        blocks_ms=measured,
        median_ms=float(np.median(measured)),
        pool_mib=graph.pool_bytes / 2**20,
    )


def check(number: int, count: int, gpu: bool) -> None:
    """Verify every registered pruning of one teacher against full-frame decoding and crop training."""
    parent = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    frames = inputs(parent)
    checks = []
    for depth in range(parent.network.get("depth", 2) + 1):
        for skip in (False, True):
            file = ROOT / "alignment" / filename(number, count, depth, skip)
            if not file.exists():
                continue
            options = parent.network | dict(depth=depth, skip_trunk=skip)
            plan = replace(
                parent,
                number=9999,
                initial=number,
                architecture="compact_v1",
                network=options,
                options={"refit": count},
            )
            model = plan.build().eval().to(memory_format=torch.channels_last)
            stride = model.stride
            region = frames[:2, :, : 400 // stride, : 624 // stride]
            with torch.no_grad():
                complete = model.decode(region)
                tiled = model.decode(region, core=128)
                torch.testing.assert_close(complete, tiled, atol=5e-6, rtol=1e-5)
            batch = frames[:2].contiguous(memory_format=torch.channels_last)
            codes = batch[:, :, 384 // stride : 640 // stride, 384 // stride : 640 // stride]
            model.decode_crop(
                codes, batch, torch.full((len(codes), 2), 384)
            ).square().mean().backward()
            for key, parameter in model.named_parameters():
                if parameter.grad is None or not parameter.grad.isfinite().all():
                    raise ValueError(key)
            model.zero_grad(set_to_none=True)
            row = json.loads(file.with_suffix(".json").read_text())
            row["tile_error"] = (complete - tiled).abs().max().item()
            if gpu:
                row.update(screen(model, frames))
            checks.append(row)
            print(number, depth, skip, row["tile_error"], row.get("median_ms"), flush=True)
    if not checks:
        raise FileNotFoundError(number)
    destination = ROOT / "compact"
    destination.mkdir(parents=True, exist_ok=True)
    suffix = "gpu" if gpu else "cpu"
    (destination / f"{number:04d}_{count}_{suffix}.json").write_text(
        json.dumps(checks, indent=2) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("numbers", nargs="+", type=int)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    for number in args.numbers:
        check(number, args.count, args.gpu)


if __name__ == "__main__":
    main()
