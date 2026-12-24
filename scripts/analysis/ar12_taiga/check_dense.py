"""Measure the end-to-end effect of fused BF16 gates and optional eight-bit dense operators."""

import argparse
import json
import random
import statistics
import sys

import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.float8 import specialize
from stdev.pipelines.taiga.replay import CudaDecoder
from stdev.pipelines.taiga.transport import Transport
from stdev.vaes.taiga import TaigaDecoder

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/analysis/ar12_taiga"))
from check_compact import PHASE, inputs, load_run, timing
from reduced import FOLDER


@torch.inference_mode()
def run(number: int, repeats: int, calls: int | None, gate_only: bool) -> None:
    phase = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    (package,) = (phase / "packages" / plan.name).glob("*.safetensors")
    base = TaigaDecoder(package).accelerated().model
    frames = inputs(plan)
    sample = frames[:1].cuda()
    if calls:
        base.calls = calls
    scales = (
        {}
        if gate_only
        else json.loads((FOLDER / f"round_{number:04d}_576_16_14303.json").read_bytes())["scales"]
    )
    modes = ["reference"]
    if isinstance(base, Transport):
        modes.append("gate")
    if not gate_only:
        modes.extend(("input", "output", "all"))
    tag = "_gate" if gate_only else ""
    path = FOLDER / f"gpu_{number:04d}_{getattr(base, 'calls', 1)}{tag}.json"
    if path.exists():
        raise FileExistsError(path)
    graphs = {}
    for label in modes:
        rendered = specialize(base, label, scales)
        graphs[label] = CudaDecoder(
            rendered.decode, sample, noise_scale=base.noise, native_stride=base.stride
        )
    summary = {
        key: dict(pool=g.pool_bytes / 2**20, rms=[], maximum=[], medians=[])
        for key, g in graphs.items()
    }
    for index, frame in enumerate(frames[4:9].split(1)):
        codes = frame.cuda()
        predicted = graphs["reference"](codes, seed=917 + index)
        for name, graph in graphs.items():
            error = (predicted - graph(codes, seed=917 + index)).abs().mul(255)
            if not error.isfinite().all():
                raise ValueError(name)
            summary[name]["rms"].append(error.square().mean().sqrt().item())
            summary[name]["maximum"].append(error.amax().item())
    rng = random.Random(4193)
    for _ in range(repeats):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            block = timing(graphs[name], frames, False)
            summary[name]["medians"].append(block["latency_ms"])
    for name, record in summary.items():
        record["median"] = statistics.median(record["medians"])
        print(
            number, name, record["median"], max(record["rms"]), max(record["maximum"]), flush=True
        )
    report = dict(
        run=number,
        calls=getattr(base, "calls", 1),
        results=summary,
        gpu=torch.cuda.get_device_name(),
    )
    FOLDER.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("number", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--calls", type=int)
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    run(args.number, args.repeats, args.calls, args.gate_only)
