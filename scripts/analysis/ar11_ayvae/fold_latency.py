"""Compare one-step deployment representations on a single card and the same Axis draws."""

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.profiling import measure_latency
from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from fold import PHASE, ROOT, convert, original


@torch.no_grad()
def compare(parent: str, effort: int) -> list[dict]:
    run = load_run(ROOT / "runs" / f"run_{parent}.py")
    maps = np.load(
        BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_ayvae" / f"{run.source}_rgb.npy", mmap_mode="c"
    )
    inputs = torch.from_numpy(maps[:64]).cuda()
    settings = dict(steps=1, shift=1.0, temperature=1.0, seed=0, weights="model")
    results = []
    for method in ("original", "constant", "affine"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        model, factory = original(parent, "model", effort)
        model = convert(model.to("cuda", torch.bfloat16), method)
        sampler = factory(model, run.source, settings)
        single = sampler(inputs[:1], 1)
        duration = measure_latency(lambda sample=sampler: sample(inputs[:1], 1), 10, 100)
        peak = (torch.cuda.max_memory_allocated() - start) / 2**20
        codes = torch.cat([sampler(batch, 1).cpu() for batch in inputs.split(8)])
        if method == "original":
            reference = codes
            first = single.clone()
        error = codes - reference
        assert torch.isfinite(error).all()
        record = dict(
            parent=parent,
            effort=effort,
            method=method,
            source=run.source,
            samples=len(codes),
            single_max=float((single - first).abs().max()),
            maximum=float(error.abs().max()),
            rmse=float(error.square().mean().sqrt()),
            relative=float(error.norm() / reference.norm()),
            parameters=sampler.parameters,
            latency=duration,
            peak_mib=peak,
        )
        print(record, flush=True)
        results.append(record)
        del sampler, model, codes, single, error
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("parent")
    parser.add_argument("--effort", type=int)
    args = parser.parse_args()
    run = load_run(ROOT / "runs" / f"run_{args.parent}.py")
    effort = args.effort or run.efforts[0]
    results = compare(args.parent, effort)
    folder = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "fold" / args.parent
    folder.mkdir(exist_ok=True, parents=True)
    (folder / f"latency_{effort}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
