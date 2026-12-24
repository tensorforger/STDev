"""Calibrate and time narrower Low decoders on disjoint screened training rows only."""

import argparse
import json
import sys
from dataclasses import asdict, replace

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from stdev.benchmark.run_files import load_run
from stdev.paths import REPOSITORY_ROOT
from stdev.pipelines.taiga.direct import SPACES, Direct

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar12_taiga"))
from check_compact import PHASE, TAIGA, inputs, timing
from compact_v1 import DEFAULTS
from initialize import construct
from narrow import digest, fit
from thin_v1 import FOLDER, filename


@torch.inference_mode()
def measure(model: Direct, frames: torch.Tensor) -> dict:
    """Check captured RGB against eager, then time five blocks of [37,C,h,w] FP32 training means."""
    from stdev.pipelines.taiga.accelerated import capture_optimized

    model = (
        model.eval()
        .requires_grad_(False)
        .to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
    )
    example = frames[:1].cuda()
    capture = capture_optimized(model, example, fused_context=True)
    change = (model.decode(example) - capture(example)) * 255
    rms = change.square().mean().sqrt().item()
    if not np.isfinite(rms) or rms > 0.5:
        raise ValueError(rms)
    samples = [timing(capture, frames, False)["latency_ms"] for _ in range(5)]
    return dict(latency_ms=float(np.median(samples)), medians=samples, rms=rms)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    parser.add_argument("stage", choices=("width", "branch", "middle", "fine"))
    parser.add_argument("widths", nargs="+", type=int)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Use the existing fitted projections")
    args = parser.parse_args()
    plan = load_run(PHASE / "runs" / f"run_{args.run:04d}.py").plan
    if plan.effort != "low":
        raise ValueError(plan.effort)
    info = dict(
        space=asdict(SPACES[plan.source]), effort="low", network=DEFAULTS | plan.network, fit={}
    )
    path = plan.output() / "checkpoints" / "model.safetensors"
    teacher = construct(info)
    teacher.load_state_dict(load_file(path))
    ids = {c: filename(args.run, args.stage, c, 512) for c in args.widths}
    FOLDER.mkdir(parents=True, exist_ok=True)
    parent = digest(path)
    if not (args.gpu or args.verify):
        entries = json.loads((TAIGA / "index.json").read_text())[:576]
        if {s for s, _ in entries} != {0}:
            raise ValueError("Expected the first training shard")
        means = np.load(TAIGA / f"{plan.source}_000.npy", mmap_mode="r")
        trial = fit(teacher, info, means, args.stage, args.widths, indices=[i for _, i in entries])
        for width, (model, config) in trial.items():
            name = ids[width]
            record = config["fit"]["pruning"] | dict(
                id=name, parent_sha256=parent, source=plan.source, network=config["network"]
            )
            output = FOLDER / f"{name}.safetensors"
            if output.exists():
                raise FileExistsError(output)
            save_file(
                {key: x.contiguous() for key, x in model.state_dict().items()},
                output,
                metadata=dict(id=name, parent_sha256=parent),
            )
            output.with_suffix(".json").write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n"
            )
            print(name, "RGB RMS", record["rms_levels"], flush=True)
    frames = inputs(plan)
    results = {}
    if args.gpu:
        results["parent"] = measure(teacher, frames)
    for width, name in ids.items():
        adjusted = replace(
            plan,
            number=9999,
            architecture="thin_v1",
            initial=args.run,
            checkpoint="model",
            network=plan.network | {args.stage: width},
            options={"narrow_stage": args.stage, "calibration": 512},
        )
        candidate = adjusted.build()
        sample = frames[:2, :, :24, :32]
        prediction = candidate.local(sample, candidate.context(sample))
        prediction.abs().mean().backward()
        if not all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in candidate.parameters()
        ):
            raise ValueError("Invalid gradient")
        with torch.no_grad():
            full = prediction * 0.5 + 0.5
            tiled = candidate.decode(sample, core=128)
            torch.testing.assert_close(tiled, full, atol=1e-4, rtol=1e-4)
        print(name, "max tile error", (tiled - full).abs().max().item(), flush=True)
        if args.gpu:
            results[name] = measure(candidate, frames)
    if args.gpu:
        filename_key = f"timing_{args.run:04d}_{args.stage}.json"
        with (FOLDER / filename_key).open("x") as file:
            json.dump(results, file, indent=2, allow_nan=False)
        print({k: v["latency_ms"] for k, v in results.items()})


if __name__ == "__main__":
    main()
