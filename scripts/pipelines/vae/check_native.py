"""Cross-check distributed native compositing against the three AR10 controls."""

import argparse
import json
import sys

import torch
import torch.distributed as distributed

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, research_run_directory
from stdev.pipelines.vae.alpha import AlphaCodec, TeacherPair
from stdev.pipelines.vae.engine import initialize, rank, world
from stdev.pipelines.vae.layer_evaluation import native
from stdev.pipelines.vae.model import LocalKVAE, verify_file

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
from benchmark import reference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["0042", "oracle", "ming"])
    args = parser.parse_args()
    initialize()
    root = BENCHMARK_OUTPUTS_DIRECTORY / "ar10_rgba"
    for name in args.models:
        if name == "0042":
            original = research_run_directory("ar10_rgba", "run_0042")
            prior = original / "benchmark"
            path = original / "checkpoints" / "model.pt"
            verify_file(path, "79a458719a5318927995bbe488b03a773d3983779d57a09a71dc36a25fd0e41a")
            model = TeacherPair(LocalKVAE(), AlphaCodec())
            model.load_state_dict(
                torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            )
            model.to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
        elif name in ("oracle", "ming"):
            prior = root / f"reference_{name}"
            model = reference(name)
        else:
            raise ValueError(f"Unknown control {name}")
        expected = json.loads((prior / "metrics.json").read_text())["rgba"]["metrics"]["native"]
        result = native(
            model.eval().requires_grad_(False),
            root / f"production_v1_{name}",
            name,
            0,
            oracle=name == "oracle",
        )
        errors = {key: abs(value - expected[key]) for key, value in result.items()}
        if rank() == 0:
            print("Control", name, "max error", max(errors.values()), flush=True)
        if max(errors.values()) > 1e-5:
            raise ValueError(f"AR10 {name} changed {errors}")
        del model
        torch.cuda.empty_cache()
    if world() > 1:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
