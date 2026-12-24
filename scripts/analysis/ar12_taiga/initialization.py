"""Evaluate the exact initialization of a decoder before training, including all folded readouts."""

import argparse
import importlib
import sys
from pathlib import Path

import cv2
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import MODELS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import measure


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("number", type=int)
    parser.add_argument("--time-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    trial = load_run(RESEARCH_DIRECTORY / "ar12_taiga" / "runs" / f"run_{args.number:04d}.py")
    plan = trial.plan
    torch.manual_seed(plan.seed)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    model = plan.build(initialize=True)
    decode, options = importlib.import_module(plan.architecture).renderer(model, plan)
    info = dict(
        name=plan.name,
        source=plan.source,
        reference=False,
        weights=f"Taiga {plan.name} initialization",
        label=f"#{plan.number:04d} {plan.label} before training",
        effort=plan.effort,
        training_seconds=0,
        steps=0,
        parameters=sum(p.numel() for p in model.parameters()),
        sampler="direct",
        precision="bfloat16",
        graph=False,
    )
    torch.manual_seed(917)
    measure(decode, info | options, plan.output() / "benchmark" / "initial", before, args.time_only)


if __name__ == "__main__":
    main()
