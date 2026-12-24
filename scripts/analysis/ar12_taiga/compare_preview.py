"""Measure additional pointwise fusion on the same GPU and the same 37 screened training means."""

import argparse
import json
import random
import sys
from dataclasses import replace

import numpy as np
import torch
from safetensors.torch import load_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.direct import Direct
from stdev.pipelines.taiga.preview import FastPreview
from stdev.pipelines.taiga.replay import CudaDecoder

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar12_taiga"))
from check_compact import PHASE, inputs, load_run, timing

from stdev.pipelines.taiga.fused_preview import FusedPreview

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "fusion"


@torch.inference_mode()
def check(number: int, compact: bool, blocks: int) -> None:
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    frames = inputs(plan)
    if compact:
        network = plan.network | dict(depth=0, skip_trunk=True)
        plan = replace(
            plan,
            number=9999,
            initial=number,
            network=network,
            options={"refit": 512},
            architecture="compact_v1",
        )
        model = plan.build()
    else:
        shape = dict(kind="preview", width=128, depth=2, middle=64, fine=32)
        model = Direct(plan.source, **(shape | plan.network))
        model.load_state_dict(load_file(plan.output() / "checkpoints" / "model.safetensors"))
    model.eval().requires_grad_(False).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    example = frames[:1].cuda()
    modules = dict(
        current=FastPreview(model),
        affine=FusedPreview(model, False),
        complete=FusedPreview(model, True),
    )
    variants = {k: CudaDecoder(v, example) for k, v in modules.items()}
    readings = {k: [] for k in variants}
    errors = {k: [] for k in variants}
    for x in frames.split(1):
        codes = x.cuda()
        reference = variants["current"](codes)
        for k, decode in variants.items():
            diff = (reference - decode(codes)).abs() * 255
            errors[k].append(
                torch.stack([diff.square().mean(), diff.amax(), (diff > 1).float().mean()])
            )
    rng = random.Random(18734)
    for _ in range(blocks):
        order = list(variants)
        rng.shuffle(order)
        for k in order:
            readings[k].append(timing(variants[k], frames, False)["latency_ms"])
    summary = dict(
        run=number, compact=compact, gpu=torch.cuda.get_device_name(), blocks=blocks, entries={}
    )
    for k in variants:
        measures = torch.stack(errors[k])
        row = dict(
            median_ms=float(np.median(readings[k])),
            times=readings[k],
            rms=measures[:, 0].mean().sqrt().item(),
            maximum=measures[:, 1].max().item(),
            fraction=measures[:, 2].mean().item(),
        )
        summary["entries"][k] = row
        print(
            number,
            compact,
            k,
            round(row["median_ms"], 4),
            round(row["rms"], 5),
            row["maximum"],
            flush=True,
        )
        if not np.isfinite(row["rms"]) or row["rms"] > 0.75:
            raise ValueError(row)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    name = f"{number:04d}" + ("_compact" if compact else "")
    with (OUTPUT / f"{name}.json").open("x") as handle:
        handle.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("number", type=int, nargs="+")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    for n in args.number:
        check(n, False, args.blocks)
        if args.compact:
            check(n, True, args.blocks)


if __name__ == "__main__":
    main()
