"""Check portable Taiga inference with fused kernels on independent 4KLSDB diagnostic crops."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY
from stdev.vaes.taiga import TaigaDecoder


def discrepancy(test: Tensor, reference: Tensor) -> dict[str, float]:
    """Compare two unclipped FP32 tensors [B,3,H,W] in nominal unit range. Return RGB levels."""
    if test.shape != reference.shape or test.dtype != reference.dtype:
        raise AssertionError((test.shape, test.dtype))
    error = 255 * (test.to(reference.device) - reference).abs()
    if not error.isfinite().all():
        raise ValueError("Nonfinite optimized decode")
    return dict(
        mae=error.mean().item(), rms=error.square().mean().sqrt().item(), maximum=error.max().item()
    )


@torch.inference_mode()
def check(path: Path) -> None:
    """Test non-square shapes, fixed noise, the graph and the offloaded renderer on one package."""
    original = TaigaDecoder(path)
    directory = BENCHMARK_DATA_DIRECTORY / "taiga_4klsdb_tail"
    means = np.load(directory / f"{original.source}.npy", mmap_mode="r")
    decoder = original.accelerated()
    if decoder is original or decoder.accelerated() is not decoder:
        raise ValueError("The public API must keep the two execution paths separate")
    flow = decoder.metadata["architecture"] != "direct"
    result = []
    for index, (rows, cols) in enumerate(((336, 528), (640, 384))):
        h, w = rows // decoder.stride, cols // decoder.stride
        codes = torch.tensor(
            means[index : index + 1, :, :h, :w], device=decoder.device, dtype=torch.float32
        ).contiguous()
        seed = 139 + index
        reference = original.decode(codes, seed=seed)
        assert reference.shape == (1, 3, rows, cols)
        torch.cuda.synchronize()
        start = time.perf_counter()
        actual = decoder.decode(codes, seed=seed)
        torch.cuda.synchronize()
        full_time = time.perf_counter() - start
        baseline = discrepancy(actual, reference)
        graph = decoder.capture(codes)
        torch.testing.assert_close(graph(codes, seed=seed), actual, atol=0, rtol=0)
        del graph
        start = time.perf_counter()
        tile = decoder.decode(codes, core=256, destination="cpu", seed=seed, offload_tokens=flow)
        torch.cuda.synchronize()
        tile_time = time.perf_counter() - start
        tiled = discrepancy(tile, actual)
        if max(tiled["rms"], baseline["rms"]) > 2:
            raise ValueError((baseline, tiled))
        torch.testing.assert_close(original.decode(codes, seed=seed), reference, atol=0, rtol=0)
        result.append(
            dict(
                shape=[rows, cols],
                seed=seed,
                core=256,
                offload_tokens=flow,
                full_seconds=full_time,
                tiled_seconds=tile_time,
                standard_error=baseline,
                tile_error=tiled,
            )
        )
        print(path.name, result[-1], flush=True)
    root = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "fusion"
    root.mkdir(exist_ok=True, parents=True)
    name = "package_" + original.metadata["run"] + "_" + original.metadata["checkpoint"]
    with (root / (name + ".json")).open("x") as stream:
        stream.write(
            json.dumps(dict(weights=original.metadata, checks=result), indent=2, allow_nan=False)
            + "\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("packages", nargs="+", type=Path)
    options = parser.parse_args()
    for path in options.packages:
        check(path)


if __name__ == "__main__":
    main()
