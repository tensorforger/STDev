"""Time complete Low decodes with alternate layouts of the final convolution."""

import argparse
import copy
import json
import random
import statistics
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.direct import Direct
from stdev.pipelines.taiga.fused_context import ContextPreview
from stdev.pipelines.taiga.fused_preview import FusedPreview
from stdev.pipelines.taiga.replay import CudaDecoder

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar12_taiga"))
from check_compact import PHASE, inputs, load_run, timing
from emit_shapes import shapes

from stdev.pipelines.taiga.fused_rgb import Output


def destination(number: int) -> Path:
    return ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "fusion" / f"output_{number:04d}.json"


@torch.inference_mode()
def check(number: int, blocks: int) -> None:
    path = destination(number)
    if path.exists():
        raise FileExistsError(path)
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    if plan.effort != "low":
        raise ValueError(plan)
    frames = inputs(plan)
    options = dict(kind="preview", width=128, depth=2, middle=64, fine=32) | plan.network
    model = Direct(plan.source, **options)
    model.load_state_dict(load_file(plan.output() / "checkpoints" / "model.safetensors"))
    model.eval().requires_grad_(False).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    reference = FusedPreview(model)
    example = frames[:1].cuda()
    variants = {"current": CudaDecoder(ContextPreview(reference), example)}
    baseline = variants["current"]
    for config in shapes(reference.output.scale):
        label = "_".join(str(int(v)) for v in vars(config).values())
        decoder = copy.deepcopy(reference)
        decoder.output = Output(decoder.output, config)
        variants[label] = CudaDecoder(ContextPreview(decoder), example)
    times = {k: [] for k in variants}
    errors = {k: [] for k in variants}
    for frame in frames.split(1):
        x = frame.cuda()
        expected = baseline(x)
        for key, decode in variants.items():
            error = (decode(x) - expected).abs() * 255.0
            errors[key].append(
                torch.stack([error.square().mean(), error.amax(), (error > 1).float().mean()])
            )
    rng = random.Random(35655)
    for index in range(blocks):
        order = list(variants)
        rng.shuffle(order)
        for key in order:
            times[key].append(timing(variants[key], frames, False)["latency_ms"])
    summary = dict(
        number=number,
        architecture=options,
        scale=reference.output.scale,
        gpu=torch.cuda.get_device_name(),
        entries={},
    )
    for key in sorted(variants, key=lambda k: statistics.median(times[k])):
        values = torch.stack(errors[key])
        row = dict(
            median_ms=statistics.median(times[key]),
            times=times[key],
            rms=values[:, 0].mean().sqrt().item(),
            maximum=values[:, 1].max().item(),
            fraction=values[:, 2].mean().item(),
            pool_mib=variants[key].pool_bytes / 2**20,
        )
        summary["entries"][key] = row
        print(
            number,
            key,
            round(row["median_ms"], 6),
            round(row["rms"], 6),
            row["maximum"],
            row["pool_mib"],
            flush=True,
        )
        if row["rms"] > 0.1:
            raise ValueError(f"Noisy output {key}")
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("number", type=int)
    parser.add_argument("--blocks", type=int, default=7)
    args = parser.parse_args()
    check(args.number, args.blocks)
