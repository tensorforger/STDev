"""Interleave full, student and single-branch decodes on one GPU with resident weights."""

import argparse
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.benchmark.profiling import measure_latency, measure_peak_memory
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
from common import write_json
from pair import load_pair, original

SIZES = ((1024, 1024), (1080, 1920), (2160, 3840))
OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "timing"


def function(model: nn.Module, codes: torch.Tensor, part: str) -> Callable[[], torch.Tensor]:
    """Bind resident FP32 codes [1,C,1,h,w] for an RGB, opacity or full forward."""
    if part == "rgba":
        return lambda: model.decode(codes)
    if part == "alpha":
        side = codes[:, 32:].contiguous()
        return lambda: model.alpha.decode(side.squeeze(2).bfloat16()).float().add(1).mul(0.5)
    assert part == "rgb"
    rgb = codes[:, :32].contiguous()
    return lambda: model.rgb.reconstruct(rgb.squeeze(2).bfloat16()).float().add(1).mul(0.5)


def verify(model: nn.Module, example: torch.Tensor) -> bool:
    """Check branch independence against the assembled model on raw [1,C,1,h,w] codes."""
    if not model.separate or not hasattr(model.alpha, "decode"):
        return False
    combined = model.decode(example)
    parts = torch.cat([function(model, example, part)() for part in ("rgb", "alpha")], 1)
    torch.testing.assert_close(parts, combined, atol=0, rtol=0)
    return True


@torch.inference_mode()
def measure(teacher: str, students: list[str], smoke: bool) -> None:
    names = [teacher, *students]
    assert len(names) == len(set(names))
    base, weights = original(teacher)
    base.to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
    pixels = np.load(BENCHMARK_DATA_DIRECTORY / "rgba_layers_v1" / "rgba.npy", mmap_mode="r")
    crop = torch.from_numpy(pixels[266, 0].copy()).permute(2, 0, 1).float().cuda() / 255
    canvas = crop[None].repeat(1, 1, 1 if smoke else 4, 1 if smoke else 4)
    codes = base.encode(canvas).contiguous()
    sources = {teacher: dict(teacher_weights=weights)}
    pairs = {teacher: base}
    for student in students:
        parent, model, settings = load_pair(teacher, student)
        del parent
        assert settings["teacher_weights"] == weights and torch.equal(codes, model.encode(canvas))
        pairs[student] = model
        sources[student] = settings
    variants = {}
    for name, pair in pairs.items():
        variants[name] = (name, "rgba")
        if verify(pair, codes):
            for part in ("rgb", "alpha"):
                variants[name + "_" + part] = (name, part)
    report = dict(
        sources=sources,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        smoke=smoke,
        seed=390122,
        shape=list(codes.shape),
        sizes={},
    )
    rng = np.random.default_rng(report["seed"])
    for h, w in ((256, 256),) if smoke else SIZES:
        raw = codes.repeat(
            1,
            1,
            1,
            (h + canvas.size(2) - 1) // canvas.size(2),
            (w + canvas.size(3) - 1) // canvas.size(3),
        )[:, :, :, : h // 8, : w // 8].contiguous()
        label = f"{w}x{h}"
        samples = 2 if smoke else {1024: 25, 1920: 15, 3840: 7}[w]
        record = {}
        for name, (owner, part) in variants.items():
            call = function(pairs[owner], raw, part)
            output = call()
            channels = {"rgb": 3, "alpha": 1, "rgba": 4}
            assert output.shape == (1, channels[part], h, w) and torch.isfinite(output).all()
            assert output.dtype == torch.float32
            del output
            first = measure_latency(call, 1, 1)
            record[name] = dict(
                initial=first["mean"], peak_mib=measure_peak_memory(call), passes=[]
            )
            del call
        for repeat in range(1 if smoke else 5):
            for name in rng.permutation(list(variants)).tolist():
                owner, part = variants[name]
                row = record[name]
                count = 2 if smoke else max(samples, 35 if row["initial"] < 8 else samples)
                call = function(pairs[owner], raw, part)
                stats = measure_latency(call, 1 if smoke else 4, count)
                row["passes"].append(dict(**stats, repeat=repeat, count=count))
                del call
        for name, row in record.items():
            row["mean_ms"] = statistics.median(p["mean"] for p in row["passes"])
            row["p95_ms"] = statistics.median(p["p95"] for p in row["passes"])
            print(
                label,
                name,
                round(row["mean_ms"], 3),
                round(row["p95_ms"], 3),
                round(row["peak_mib"], 1),
                flush=True,
            )
        report["sizes"][label] = record
    tag = "-".join(names) + ("-smoke" if smoke else "")
    write_json(OUT / (tag + ".json"), report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher")
    parser.add_argument("students", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    measure(args.teacher, args.students, args.smoke)


if __name__ == "__main__":
    main()
