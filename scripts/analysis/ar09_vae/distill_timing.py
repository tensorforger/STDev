"""Rotate decoders on one GPU to measure comparable full RGB latency at three image sizes."""

import argparse
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.profiling import measure_latency, measure_peak_memory

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import ROOT, get_vae, verify
from distill_preview import CACHE
from response_controls import digest, read, write_json

SIZES = ((1024, 1024), (1080, 1920), (2160, 3840))
SEED = 390122
OUTPUT = ROOT / "timing"


@torch.no_grad()
def measure(model: torch.nn.Module, z: torch.Tensor, warmup: int, count: int) -> dict:
    """Pass raw FP32 codes [1,32,1,h,w] on GPU to full unclipped RGB [1,3,8h,8w] on GPU."""

    def decode() -> torch.Tensor:
        """Return unclipped FP32 [1,3,8h,8w] on the unit scale."""
        return model.decode(z)

    result = decode()
    assert result.dtype == torch.float32 and result.shape == (
        1,
        3,
        8 * z.shape[-2],
        8 * z.shape[-1],
    )
    assert torch.isfinite(result).all()
    del result
    times = measure_latency(decode, warmup, count)
    return dict(**times, count=count)


@torch.no_grad()
def benchmark(names: list[str], tag: str, smoke: bool) -> None:
    assert len(set(names)) == len(names)
    source = CACHE / "30_codes.npy"
    evidence = read(CACHE / "manifest.json")["files"][source.name]
    assert digest(source) == evidence
    sample = torch.from_numpy(np.load(source, mmap_mode="c")[:1]).unsqueeze(2).cuda()
    assert sample.dtype == torch.float32 and sample.shape == (1, 32, 1, 128, 128)
    identities = {n: verify(n) for n in names}
    decoders = {n: get_vae(n).eval().requires_grad_(False) for n in names}
    rows = {}
    rng = np.random.default_rng(SEED)
    for h, w in SIZES:
        key = f"{w}x{h}"
        z = sample.repeat(1, 1, 1, (h + 1023) // 1024, (w + 1023) // 1024)[
            :, :, :, : h // 8, : w // 8
        ].contiguous()
        values = {n: dict(passes=[]) for n in names}
        count = {1024: 25, 1920: 15, 3840: 7}[w]
        for n, m in decoders.items():
            first = measure(m, z, 1, 1)
            values[n]["initial_ms"] = first["mean"]
            values[n]["peak_mib"] = measure_peak_memory(lambda m=m: m.decode(z))
            print(key, n, round(first["mean"], 3), round(values[n]["peak_mib"], 1), flush=True)
        for rep in range(1 if smoke else 5):
            for name in rng.permutation(names).tolist():
                row = values[name]
                samples = 2 if smoke else max(count, 35 if row["initial_ms"] < 8 else count)
                result = measure(decoders[name], z, 1 if smoke else 4, samples)
                row["passes"].append(dict(repeat=rep, **result))
        for name, value in values.items():
            for field in ("mean", "p95"):
                value[field] = statistics.median(v[field] for v in value["passes"])
        rows[key] = values
        print(key, [(n, round(r["mean"], 4)) for n, r in values.items()], flush=True)
    if not smoke:
        settings = dict(
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            seed=SEED,
            weights=identities,
            codes=evidence,
            batch=1,
        )
        write_json(OUTPUT / (tag + ".json"), dict(settings=settings, sizes=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("decoders", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    benchmark(args.decoders, args.tag, args.smoke)
