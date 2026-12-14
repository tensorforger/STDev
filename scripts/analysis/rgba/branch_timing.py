"""Interleave independent opacity encoders and decoders on the same GPU and real layer."""

import argparse
import statistics
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn

from stdev.benchmark.profiling import measure_latency, measure_peak_memory
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "decoders"))
from legacy import frozen_owner
from timing import function, verify, write_json

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "branch_timing"


def encoder(model: nn.Module, alpha: torch.Tensor) -> Callable[[], torch.Tensor]:
    """Bind resident FP32 [1,1,H,W] opacity in [0,1] and produce FP32 [1,K,1,h,w] means."""

    def forward() -> torch.Tensor:
        """Return the deterministic [1,K,1,h,w] means from the independent opacity branch."""
        return model.alpha.encode((2 * alpha - 1).bfloat16())[0].unsqueeze(2).float()

    return forward


@torch.inference_mode()
def measure(names: list[str], smoke: bool, size: int) -> None:
    assert len(set(names)) == len(names)
    rng = np.random.default_rng(390122)
    pixels = np.load(BENCHMARK_DATA_DIRECTORY / "rgba_layers_v1" / "rgba.npy", mmap_mode="r")
    crop = torch.from_numpy(pixels[266, 0].copy()).permute(2, 0, 1).float().cuda() / 255
    h, w = (256, 256) if smoke else ((2160, 3840) if size == 3840 else (1024, 1024))
    canvas = crop[None].repeat(1, 1, (h + 255) // 256, (w + 255) // 256)[:, :, :h, :w].contiguous()
    opacity = canvas[:, 3:].contiguous()
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        size=[h, w],
        smoke=smoke,
        dtype="bf16",
        posterior="mean",
        hff=None,
        seed=390122,
        models={},
    )
    commands = {}
    records: dict[str, dict[str, Any]] = {}
    for name in names:
        model, checksum = frozen_owner(name)
        model.to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
        assert callable(getattr(model.alpha, "encode", None))
        code = model.encode(canvas).contiguous()
        assert verify(model, code)
        op = encoder(model, opacity)
        assert torch.equal(code[:, 32:], op())
        commands[name + "-enc"] = op
        commands[name + "-dec"] = function(model, code, "alpha")
        report["models"][name] = dict(
            weights=checksum,
            parameters=sum(p.numel() for p in model.alpha.parameters()),
            width=code.shape[1] - 32,
        )
    for name, run in commands.items():
        initial = measure_latency(run, 1, 1)
        records[name] = dict(initial=initial["mean"], peak_mib=measure_peak_memory(run), passes=[])
    for repeat in range(1 if smoke else 5):
        for name in rng.permutation(list(commands)).tolist():
            row = records[name]
            count = 2 if smoke else (35 if row["initial"] < 8 else (25 if w == 1024 else 7))
            stats = measure_latency(commands[name], 1 if smoke else 4, count)
            row["passes"].append(dict(**stats, repeat=repeat, count=count))
    for name, row in records.items():
        row["mean_ms"] = statistics.median(p["mean"] for p in row["passes"])
        row["p95_ms"] = statistics.median(p["p95"] for p in row["passes"])
        print(
            name,
            round(row["mean_ms"], 3),
            round(row["p95_ms"], 3),
            round(row["peak_mib"], 1),
            flush=True,
        )
    tag = "-".join(names) + f"-{w}"
    write_json(OUT / (tag + ".json"), dict(**report, benchmarks=records))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--size", type=int, choices=(1024, 3840), default=1024)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    measure(args.names, args.smoke, args.size)


if __name__ == "__main__":
    main()
