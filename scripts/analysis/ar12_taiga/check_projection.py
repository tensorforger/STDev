"""Compare graph output copies with direct rendering into fresh memory on Low previews."""

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.fused_context import ContextPreview
from stdev.pipelines.taiga.fused_preview import FusedPreview
from stdev.pipelines.taiga.replay import CudaDecoder
from stdev.vaes.taiga import build

sys.path[:0] = [
    str(REPOSITORY_ROOT / "scripts/pipelines/taiga"),
    str(REPOSITORY_ROOT / "scripts/analysis/ar12_taiga"),
]
from check_compact import PHASE, inputs, load_run, timing
from export import network


def validate(model: ContextPreview, frames: Tensor) -> dict[str, CudaDecoder]:
    """Verify [N,C,h,w] FP32 normalized means, output ownership and cross-stream ordering."""
    sample = frames[:1].cuda()
    copy = CudaDecoder(model, sample)
    direct = model.capture(sample)
    retained = []
    expected = []
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    cube = frames.cuda()
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    for index, codes in enumerate(cube.split(1)):
        with torch.cuda.stream(streams[index % 2]):
            expected.append(copy(codes))
            retained.append(direct(codes))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    assert len({p.data_ptr() for p in retained}) == len(frames)
    for a, b in zip(expected, retained, strict=True):
        torch.testing.assert_close(b, a, atol=0, rtol=0, check_stride=True)
    return {"copy": copy, "direct": direct}


@torch.inference_mode()
def check(number: int, repeats: int, tag: str) -> None:
    """Compare shuffled blocks at 1024² on 37 native training means."""
    target = (
        ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/fusion" / f"projection_{number:04d}_{tag}.json"
    )
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        raise FileExistsError(target)
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    assert plan.effort == "low"
    weights = load_file(plan.output() / "checkpoints/model.safetensors")
    architecture, options, weights = network(plan, weights)
    model = build(dict(source=plan.source, architecture=architecture, network=options))
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    preview = ContextPreview(FusedPreview(model).eval(), fused_rgb=True)
    frames = inputs(plan)
    stride = model.stride
    validate(preview, frames[:8, :, : 608 // stride, : 720 // stride].contiguous())
    graphs = validate(preview, frames)
    results = {
        name: dict(
            medians=[],
            p95=[],
            pool_mib=graph.pool_bytes / 2**20,
            resident_mib=graph.resident_bytes / 2**20,
        )
        for name, graph in graphs.items()
    }
    generator = random.Random(73403)
    for _ in range(repeats):
        keys = list(graphs)
        generator.shuffle(keys)
        for key in keys:
            measured = timing(graphs[key], frames, False)
            results[key]["medians"].append(measured["latency_ms"])
            results[key]["p95"].append(measured["p95_ms"])
            results[key]["peak_mib"] = measured["workspace_mib"]
    for key, entry in results.items():
        entry["median"] = statistics.median(entry["medians"])
        print(number, key, entry["median"], entry["pool_mib"], entry["peak_mib"], flush=True)
    target.write_text(
        json.dumps(
            dict(run=number, repeats=repeats, gpu=torch.cuda.get_device_name(), results=results),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="+")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--tag", default="initial")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.repeats < 3:
        parser.error("Choose a filename tag and at least three blocks")
    for number in args.numbers:
        check(number, args.repeats, args.tag)
