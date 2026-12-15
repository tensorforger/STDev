"""Count parameters and dense forward work of RGB AR11 candidates using only PyTorch meta tensors."""

import argparse
import json
import sys
from pathlib import Path
from types import ModuleType

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from stdev.benchmark.run_files import load_run
from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.flux2.model import FluxUpscalerTransformer, ModelConfig

sys.path.insert(0, str(Path(__file__).parent))
from fold import convert

PHASE = RESEARCH_DIRECTORY / "ar11_ayvae"
CANDIDATES = {100: (24, 1152, 512, 640), 20: (16, 576, 512, 320), 5: (14, 256, 256, 192)}


def run_module(name: str) -> ModuleType:
    run = load_run(PHASE / "runs" / f"run_{name}.py")
    return sys.modules[run.get_name()]


def parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def operations(model: nn.Module) -> tuple[int, int]:
    """Count matrix and convolution FLOPs on one 512² → 1024² RGB pair, with the source encoded once."""
    with FlopCounterMode(display=False) as counter:
        features = model.source_encoder(torch.empty(1, 32, 64, 64, device="meta"))
        source_ops = counter.get_total_flops()
        shape = (1, 32, 128, 128)
        prediction = model.velocity(
            torch.empty(shape, device="meta"),
            torch.ones(1, device="meta"),
            features,
            torch.empty(shape, device="meta"),
        )
    if prediction.shape != shape:
        raise ValueError(prediction.shape)
    total = counter.get_total_flops()
    if not 0 < source_ops < total:
        raise ValueError("Unexpected counter result")
    return source_ops, total - source_ops


def reference_counts(width: int, depth: int, condition: int, source: int) -> int:
    """Count an identically sized RGB transformer with the repository's existing HFF embedding."""
    return parameters(
        FluxUpscalerTransformer(
            ModelConfig(
                width=width,
                depth=depth,
                head_dim=64,
                mlp_hidden=4 * width,
                condition_dim=condition,
                source_encoder_width=source,
            )
        )
    )


@torch.no_grad()
def family(sizes: dict[int, tuple[int, int, int, int]]) -> dict:
    architecture = run_module("0029")
    nested = run_module("0032")
    records = {}
    with torch.device("meta"):
        parent = architecture.Network(*sizes[100])
        state = parent.state_dict()
        for effort, (depth, width, condition, source) in sizes.items():
            model = architecture.Network(depth, width, condition, source)
            if effort != 100:
                for key, value in model.named_parameters():
                    projected = nested.project(key, state[key], value.shape)
                    if projected.shape != value.shape:
                        raise ValueError((effort, key, value.shape, projected.shape))
            raw = parameters(model)
            hff = reference_counts(width, depth, condition, source)
            embedding = parameters(model.conditioning)
            if hff - raw != embedding + condition:
                raise ValueError("HFF template differs beyond the expected embedding")
            encoding, velocity = operations(model)
            folded = convert(model.eval(), "affine")
            fixed_source, fixed_body = operations(folded)
            if fixed_source != encoding or fixed_body > velocity:
                raise ValueError("The fixed-time conversion changed an unexpected operation")
            records[effort] = dict(
                width=width,
                depth=depth,
                condition=condition,
                source=source,
                heads=width // 64,
                parameters=raw,
                fixed_parameters=parameters(folded),
                hff_example_parameters=hff,
                fixed_bf16_mib=2 * parameters(folded) / 2**20,
                encoder_ops=encoding,
                velocity_ops=velocity,
                forward_ops=encoding + velocity,
                four_step_ops=encoding + 4 * velocity,
                fixed_ops=fixed_source + fixed_body,
            )
    large = records[100]["forward_ops"]
    small = sum(records[key]["forward_ops"] for key in (20, 5))
    for record in records.values():
        record["relative_work"] = record["forward_ops"] / large
        record["relative_parameters"] = record["parameters"] / records[100]["parameters"]
    return dict(
        models=records,
        paired_work_reduction=large / (2 * large + 3 * small),
        ratio_four_to_thirty=(records[100]["encoder_ops"] + 4 * records[100]["velocity_ops"])
        / (records[100]["encoder_ops"] + 30 * records[100]["velocity_ops"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    measured = family(run_module("0029").SIZES)
    candidates = family(CANDIDATES)
    if args.json:
        print(json.dumps(dict(proxy=measured, candidates=candidates), indent=2))
        return
    print(
        "| Scale | Width × depth | Source | Time | Raw M | Fixed M | Fixed MiB | One TFLOP | Relative | HFF example M |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for group, results in (("Proxy", measured), ("Candidate", candidates)):
        for row in results["models"].values():
            print(
                f"| {group} | {row['width']} × {row['depth']} | {row['source']} | {row['condition']} | {row['parameters'] / 1e6:.3f} | {row['fixed_parameters'] / 1e6:.3f} | {row['fixed_bf16_mib']:.2f} | {row['forward_ops'] / 1e12:.3f} | {row['relative_work']:.1%} | {row['hff_example_parameters'] / 1e6:.3f} |"
            )
    for group, results in (("Proxy", measured), ("Candidate", candidates)):
        print(
            f"{group} relative 4/30 work {results['ratio_four_to_thirty']:.2%}, ideal saving from sharing labels {results['paired_work_reduction']:.2%}"
        )


if __name__ == "__main__":
    main()
