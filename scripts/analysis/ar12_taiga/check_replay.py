"""Test graph storage and call independence with actual training means on multiple CUDA streams."""

import argparse
import importlib

import numpy as np
import torch
from safetensors.torch import load_file

from stdev.benchmark.run_files import load_run
from stdev.paths import BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.taiga.replay import CudaDecoder


@torch.inference_mode()
def check(number: int, precision: str) -> None:
    run = load_run(RESEARCH_DIRECTORY / "ar12_taiga" / "runs" / f"run_{number:04d}.py")
    model = run.plan.build(initialize=False)
    model.load_state_dict(
        load_file(run.plan.output() / "checkpoints" / "model.safetensors"), strict=True
    )
    model.eval().requires_grad_(False).to(
        device="cuda", dtype=getattr(torch, precision), memory_format=torch.channels_last
    )
    backend = "tile_v1" if run.plan.architecture == "pyramid_v1" else run.plan.architecture
    decode = importlib.import_module(backend).decode
    path = BENCHMARK_DATA_DIRECTORY / "taiga_4klsdb_tail" / f"{run.source}.npy"
    codes = torch.tensor(np.load(path, mmap_mode="r")[:8], device="cuda", dtype=torch.float32)
    if hasattr(model, "noise"):
        replay = CudaDecoder(model.decode, codes[:1], noise_scale=model.noise)
    else:
        replay = CudaDecoder(lambda x: decode(model, x, core=0), codes[:1])
    streams = [torch.cuda.Stream() for _ in range(3)]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    results = []
    for i, sample in enumerate(codes.split(1)):
        with torch.cuda.stream(streams[i % 3]):
            results.append(replay(sample, seed=711 + i))
    torch.cuda.synchronize()
    assert len({tensor.data_ptr() for tensor in results}) == len(codes)
    for i, (x, y) in enumerate(zip(codes.split(1), results, strict=True)):
        torch.manual_seed(711 + i)
        expected = decode(model, x, core=0)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        torch.manual_seed(711 + i)
        torch.testing.assert_close(replay(x), expected, rtol=0, atol=0)
        if getattr(model, "noise", 0) and torch.equal(replay(x), expected):
            raise AssertionError("The default noise draw stayed fixed across replays")
    for sample in (codes[:2], codes[:1].half(), codes[:1].cpu()):
        try:
            replay(sample)
        except ValueError:
            continue
        raise AssertionError("Graph accepted incompatible input")
    print(
        run.get_name(),
        precision,
        "resident MiB",
        replay.resident_bytes / 2**20,
        "graph pool MiB",
        replay.pool_bytes / 2**20,
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=int)
    args = parser.parse_args()
    for number in args.runs:
        for precision in ("bfloat16", "float16"):
            check(number, precision)


if __name__ == "__main__":
    main()
