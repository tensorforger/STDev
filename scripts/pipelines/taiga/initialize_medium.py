"""Prepare a one-call Medium decoder or reuse a trained Taiga flow with the lighter WiT readout."""

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.taiga.direct import SPACES
from stdev.weights import weight_path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from adapt import description, digest, restore
from bridge_v1 import load_original, transfer, transfer_readout
from initialize import OUTPUT, TrainableBridge, TrainableFlow, construct, write


def matched(name: str, seed: int) -> tuple[TrainableBridge, dict]:
    """Fold the released fixed-time predictor and use the opaque RGB path of the Ay WiT."""
    donor, stats = load_original(name)
    fingerprint = digest(weight_path(f"steppe_{name}_to_ay_1step"))
    info = dict(
        space=asdict(SPACES[name]),
        effort="medium",
        seed=seed,
        network=dict(readout="medium", noise=1.0),
        fit=dict(donor=name, matched=True, translator_sha256=fingerprint),
    )
    model = construct(info)
    if not isinstance(model, TrainableBridge):
        raise TypeError(type(model))
    transfer(model, donor, stats)
    return model, info


@torch.no_grad()
def from_flow(
    source: TrainableFlow,
    parent: dict,
    fingerprint: str,
    seed: int,
    calls: int,
    shift: float | None = None,
    correction: float | None = None,
) -> tuple[TrainableBridge | TrainableFlow, dict]:
    """Retain a native flow's projection and residual coordinates. Replace the entire RGB readout."""
    if (
        not isinstance(source, TrainableFlow)
        or source.readout != "high"
        or parent["effort"] != "high"
    ):
        raise ValueError("Supply a High adaptation or initialization")
    if (
        calls < 1
        or (shift is not None and (not math.isfinite(shift) or shift <= 0))
        or (correction is not None and not math.isfinite(correction))
    ):
        raise ValueError("Choose at least one call, a positive shift and finite coefficients")
    network = dict(parent["network"], readout="medium")
    network.pop("native_skip", None)
    if calls == 1:
        if shift is not None or correction is not None:
            raise ValueError("Single-call folding uses fixed time one")
        for key in ("calls", "shift", "correction", "condition_width"):
            network.pop(key, None)
    else:
        network["calls"] = calls
        if shift is not None:
            network["shift"] = shift
        if correction is not None:
            network["correction"] = correction
    info = dict(
        space=parent["space"],
        effort="medium",
        seed=seed,
        network=network,
        fit=dict(matched=False, high_sha256=fingerprint, high_fit=parent["fit"]),
    )
    model = construct(info)
    if isinstance(model, TrainableBridge):
        projection = dict(
            kernel=source.align.weight,
            bias=source.align.bias,
            scale=source.scale,
            center=source.center,
            std=source.std,
        )
        transfer(model, source.predictor, projection)
    elif isinstance(model, TrainableFlow):
        transfer_readout(model)
        weights = {
            key: value for key, value in source.state_dict().items() if not key.startswith("rgb.")
        }
        weights.update({"rgb." + key: value for key, value in model.rgb.state_dict().items()})
        model.load_state_dict(weights, strict=True)
    else:
        raise TypeError(type(model))
    return model, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument(
        "--matched", choices=tuple(SPACES), help="Start from a released one-step Steppe translator"
    )
    method.add_argument("--initial", type=Path, help="Start from a portable FP32 High adaptation")
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--shift", type=float)
    parser.add_argument("--correction", type=float)
    parser.add_argument("--seed", type=int, default=12773)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    if args.matched:
        if args.calls != 1 or args.shift is not None or args.correction is not None:
            parser.error("Use --initial to choose a sampling schedule")
        model, info = matched(args.matched, args.seed)
        tag = "matched"
    else:
        parent = description(args.initial)
        fingerprint = digest(args.initial)
        source = restore(args.initial)
        model, info = from_flow(
            source, parent, fingerprint, args.seed, args.calls, args.shift, args.correction
        )
        tag = f"from_high_{args.calls}"
    name = info["space"]["name"]
    if not name.replace("_", "").isalnum():
        parser.error("Expected a safe source identifier")
    key = hashlib.sha256(json.dumps(info, sort_keys=True, allow_nan=False).encode()).hexdigest()
    path = OUTPUT / f"taiga_{name}_wit_{tag}_{key[:16]}.safetensors"
    write(model, path, info)
    print(path, flush=True)


if __name__ == "__main__":
    main()
