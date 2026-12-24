"""Measure gated update fusion on calibration images and synthetic BF16 feature maps."""

import argparse
import json
import random
import statistics
import sys

import torch
from safetensors.torch import load_file
from torch import nn

from stdev.benchmark.profiling import measure_latency
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.accelerated import accelerated_model
from stdev.pipelines.taiga.fused_flow import frozen_copy, modulate
from stdev.pipelines.taiga.replay import CudaDecoder
from stdev.vaes.taiga import build

sys.path[:0] = [
    str(REPOSITORY_ROOT / "scripts/pipelines/taiga"),
    str(REPOSITORY_ROOT / "scripts/analysis/ar12_taiga"),
]
from check_compact import PHASE, inputs, load_run
from export import network
from gated_projection import Chain, combine

CONFIGURATIONS = (
    (4, 4),
    (2, 2),
    (1, 1),
    (8, 8),
    (1, 2),
    (2, 4),
    (4, 8),
    (1, 4),
    (2, 8),
    (8, 4),
    (4, 2),
)


def save(name: str, summary: dict) -> None:
    """Persist every block, including slower and numerically different variants."""
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    print(payload, flush=True)
    folder = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/fusion"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"exact_gate_{name}.json").open("x") as stream:
        stream.write(payload)


def synthetic(width: int) -> None:
    """Check exactness for batch two and time one full 128×128 activation with events."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x, y = torch.randn(2, 2, 96, 128, width, device="cuda", dtype=torch.bfloat16)
        g, m = torch.randn(2, 2, width * 6, device="cuda", dtype=torch.bfloat16)
        reference = []
        for part in (0, 3):
            out = x + g[:, None, None].chunk(6, dim=-1)[5 - part] * y
            reference.append((out, modulate(out, m, part)))
        scores = {}
        graphs = {}
        options = [None, *CONFIGURATIONS]
        for config in options:
            mismatch = 0
            if config:
                for part, expected in zip((0, 3), reference, strict=True):
                    pair = combine(x, y, g, m, part, *config)
                    torch.testing.assert_close(pair[0], expected[0], atol=0, rtol=0)
                    mismatch += int((pair[1] != expected[1]).sum())
            label = "original" if config is None else "_".join(str(v) for v in config)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                if config:
                    output = combine(x, y, g, m, 0, *config)
                else:
                    tmp = x + g[:, None, None].chunk(6, dim=-1)[5] * y
                    output = tmp, modulate(tmp, m, 0)
            graphs[label] = (graph, output)
            scores[label] = dict(times=[], differences=mismatch)
        rng = random.Random(1703)
        for _ in range(7):
            order = list(graphs)
            rng.shuffle(order)
            for label in order:
                graph = graphs[label][0]
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                graph.replay()
                begin.record()
                for _ in range(24):
                    graph.replay()
                end.record()
                end.synchronize()
                scores[label]["times"].append(begin.elapsed_time(end) * 1000 / 24)
        for series in scores.values():
            series["median"] = statistics.median(series["times"])
        save(f"synthetic_{width}", dict(width=width, shape=list(x.shape), trials=scores))


def full(number: int) -> None:
    """Compare complete decoders on training images, using the same noise for both graphs."""
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    means = inputs(plan)[:7].cuda()
    weights = load_file(plan.output() / "checkpoints" / "model.safetensors")
    kind, parameters, weights = network(plan, weights)
    model = build(dict(architecture=kind, source=plan.source, network=parameters))
    model.load_state_dict(weights)
    del weights
    model = (
        model.eval()
        .requires_grad_(False)
        .to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
    )
    if number == 115:
        model.calls = 3
        model.shift = 5 / 6
    example = means[:1]
    original = accelerated_model(model)
    graphs = {}
    results = {}
    for settings in [None, (4, 4), (2, 2)]:
        candidate = frozen_copy(original)
        if settings:
            predictor = candidate.predictor
            predictor.blocks = nn.ModuleList([Chain(predictor.blocks, *settings)]).eval()
        label = "original" if settings is None else "_".join(map(str, settings))
        graph = CudaDecoder(
            candidate.decode, example, noise_scale=candidate.noise, native_stride=candidate.stride
        )
        graphs[label] = graph
        results[label] = dict(times=[], maximum=0, changed=0, pool=graph.pool_bytes / 2**20)
    for index, x in enumerate(means[:3].split(1)):
        base = graphs["original"](x, seed=917 + index)
        for name, graph in graphs.items():
            if name != "original":
                check = graph(x, seed=917 + index)
                error = (check - base).abs() * 255
                if not torch.isfinite(error).all():
                    raise ValueError(name)
                results[name]["maximum"] = max(results[name]["maximum"], float(error.max()))
                results[name]["changed"] += int((error != 0).sum())
    rng = random.Random(912)
    for iteration in range(5):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            graph = graphs[name]
            row = means[iteration : iteration + 1]
            result = measure_latency(lambda: graph(row), 1, 3 if number == 115 else 8)
            results[name]["times"].append(result["mean"])
    for series in results.values():
        series["median"] = statistics.median(series["times"])
    save(
        f"run_{number:04d}",
        dict(number=number, calls=original.calls, gpu=torch.cuda.get_device_name(), trials=results),
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int, choices=(576, 1152, 106, 105, 112, 115))
    args = parser.parse_args()
    torch.manual_seed(887706)
    if args.index in (576, 1152):
        synthetic(args.index)
    else:
        full(args.index)


if __name__ == "__main__":
    main()
