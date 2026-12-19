"""Run a read-only diagnostic on the idle encoder GPU."""

import argparse
import importlib

import torch
from common import device_slot


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "study",
        choices=(
            "ablate",
            "attention",
            "rollout",
            "features",
            "tuning",
            "examples",
            "phase",
            "offsets",
            "relative",
            "opacity",
            "alpha_decode",
            "alpha_verify",
            "head_features",
            "late",
            "checks",
        ),
    )
    parser.add_argument("--hour", type=int, default=20)
    parser.add_argument("--weights", choices=("raw", "ema"), default="ema")
    parser.add_argument("--count", type=int)
    parser.add_argument("--mode", default="main")
    parser.add_argument("--snapshot", type=str)
    parser.add_argument("--standalone", action="store_true")
    arguments = parser.parse_args()
    study = importlib.import_module(arguments.study)
    if arguments.study == "checks":
        study.run()
        return
    with device_slot(arguments) as probe:
        study.run(probe, arguments)


if __name__ == "__main__":
    main()
