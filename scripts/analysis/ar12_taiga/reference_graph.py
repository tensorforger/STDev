"""Score a deterministic reference with the same batch-one graph replay as Taiga."""

import argparse
import sys
from pathlib import Path

import cv2
import torch

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, MODELS_DIRECTORY
from stdev.pipelines.taiga.replay import CudaDecoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_time import graph_info, load_source
from references import reference, split
from runtime import AXIS, measure


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Registered deterministic reference, e.g. flux_taef2")
    parser.add_argument("--time-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.manual_seed(917)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    source, decode, spec = reference(args.name)
    if spec.get("noise") is not None:
        raise ValueError("This replay is only for deterministic decoders")
    codes = load_source(source)
    replay = CudaDecoder(decode, codes[:1].cuda())
    checks = graph_info(replay, codes, decode, fused=False)
    info = dict(
        source=source,
        name=args.name,
        reference=True,
        graph_mib=replay.resident_bytes / 2**20,
        graph_pool_mib=checks.pop("pool_mib"),
        **spec,
        **checks,
    )
    folder = BENCHMARK_OUTPUTS_DIRECTORY / AXIS.name / ("reference_" + args.name) / "graph"
    measure(split(replay, 1), info, folder, before, time_only=args.time_only)


if __name__ == "__main__":
    main()
