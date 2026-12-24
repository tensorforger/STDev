"""Screen candidate fused paths on 37 training images, preserving noise in discrepancy tests."""

import json
import sys
import traceback

import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.replay import CudaDecoder
from stdev.vaes.taiga import TaigaDecoder

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar12_taiga"))
from check_compact import PHASE, inputs, load_run, timing

from stdev.pipelines.taiga.fused_flow import optimize

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"


@torch.inference_mode()
def main(slot: int) -> None:
    torch.set_num_threads(3)
    torch.manual_seed(129)
    if slot not in range(8):
        raise ValueError("Provide one of eight paired probes, slot 0 to 7")
    unit = slot // 2
    number = (32 if unit == 2 else 56) + slot % 2
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    frames = inputs(plan)
    sample = frames[:1].cuda()
    (path,) = (ROOT / "packages" / plan.name).glob("*.safetensors")
    package = TaigaDecoder(path)
    selected = [
        [(), ("spatial",), ("spatial", "upsample"), ("upsample",)],
        [(), ("attention",), ("attention", "depthwise"), ("attention", "depthwise", "adaptive")],
        [(), ("attention",), ("attention", "depthwise")],
        [
            (),
            ("spatial", "attention", "adaptive"),
            ("spatial", "upsample", "attention", "adaptive"),
            ("spatial", "upsample", "attention", "depthwise", "adaptive"),
        ],
    ][unit]
    seed = 5513
    exact = [
        package.decode(image.cuda(), seed=seed + i) for i, image in enumerate(frames[:5].split(1))
    ]
    summary = dict(run=number, entries={})
    output = ROOT / "fusion" / f"high_{slot}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    for modes in selected:
        components = {
            k: k in modes for k in ("spatial", "upsample", "attention", "depthwise", "adaptive")
        }
        key = "+".join(modes) or "control"
        try:
            model = optimize(package.model, **components) if modes else package.model
            graph = CudaDecoder(model.decode, sample, noise_scale=model.noise)
            errors = []
            for i, ref in enumerate(exact):
                got = graph(frames[i : i + 1].cuda(), seed=seed + i)
                error = (got - ref).abs() * 255
                errors.append(
                    torch.stack(
                        [
                            error.square().mean(),
                            error.amax(),
                            (error > 1).float().mean(),
                            (error > 3).float().mean(),
                        ]
                    )
                )
            stack = torch.stack(errors)
            result = timing(graph, frames, False)
            record = dict(
                ms=result["latency_ms"],
                p95=result["p95_ms"],
                peak_mib=result["workspace_mib"],
                pool_mib=graph.pool_bytes / 2**20,
                rms=stack[:, 0].mean().sqrt().item(),
                maximum=stack[:, 1].max().item(),
                one=stack[:, 2].mean().item(),
                three=stack[:, 3].mean().item(),
            )
            if not torch.isfinite(stack).all():
                raise ValueError(record)
            summary["entries"][key] = record
            print(number, key, record, flush=True)
            output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            del model, graph
            torch.cuda.empty_cache()
        except Exception:
            traceback.print_exc()
    if len(summary["entries"]) != len(selected):
        raise RuntimeError("Not all variants succeeded")


if __name__ == "__main__":
    main(int(sys.argv[1]))
