"""Compare deployment options with the standard AR12 timing and full-set quality functions."""

import argparse
import hashlib
import importlib
import json
import math
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator
from stdev.benchmark.run_files import load_run
from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
)
from stdev.pipelines.taiga.replay import CudaDecoder

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
from benchmark import AXIS, DIGEST, evaluate, timing, write
from photos import RGB, TAIGA
from references import split

Decode = Callable[[Tensor], Tensor]


def progress(training: dict, checkpoint: str) -> tuple[float, int]:
    """Match an intermediate checkpoint to its actual clock and optimizer update count."""
    if checkpoint in ("model", "ema"):
        return training["seconds"], training["steps"]
    label = checkpoint.removesuffix("_ema")
    for row in training.get("snapshots", []):
        if label == row["name"]:
            return row["seconds"], row["steps"]
    raise ValueError(f"Missing training time for {checkpoint}")


def detail(pixels: Tensor) -> Tensor:
    """Unclamped [B,3,H,W] nominal unit RGB to a centered luma residual [B,1,H,W]."""
    luma = pixels[:, :1] * 0.25 + pixels[:, 1:2] * 0.5 + pixels[:, 2:3] * 0.25
    smooth = functional.avg_pool2d(luma, 3, 1, 1, count_include_pad=False)
    return luma - smooth


def gradient(pixels: Tensor) -> Tensor:
    """Horizontal differences for [B,C,H,W] floating pixels, yielding [B,C,H,W-1]."""
    return pixels[..., 1:] - pixels[..., :-1]


def calibration_set(source: str) -> tuple[list[list[int]], np.ndarray, np.ndarray]:
    """Use one fixed subset of training images for all closed-form calibrations."""
    pairs = json.loads((TAIGA / "index.json").read_text())[:128]
    if {item[0] for item in pairs} != {0}:
        raise ValueError("Training calibration assumes the first shard")
    target = np.load(RGB / "000.npy", mmap_mode="r")
    codes = np.load(TAIGA / f"{source}_000.npy", mmap_mode="r")
    return pairs, target, codes


def fit_period(decode: Decode, source: str) -> tuple[Tensor, dict]:
    """Estimate a zero-DC additive RGB error [1,3,1,P,1,P] where P is the native stride."""
    pairs, target, codes = calibration_set(source)
    ids = [row for _, row in pairs]
    period = 16 if source == "h3" else 8
    sums = torch.zeros(1, 3, 1, period, 1, period, device="cuda")
    for start in range(0, len(ids), 4):
        samples = ids[start : start + 4]
        means = torch.as_tensor(codes[samples], device="cuda", dtype=torch.float32)
        truth = torch.as_tensor(target[samples], device="cuda").permute(0, 3, 1, 2).float() / 255
        values = decode(means) - truth
        grid = values.unflatten(-2, (-1, period)).unflatten(-1, (-1, period))
        sums.add_(grid.mean((0, 2, 4), keepdim=True))
    estimate = (sums - sums.mean((3, 5), keepdim=True)) / (len(ids) / 4)
    return estimate, dict(
        period=period,
        rms_levels=estimate.square().mean().sqrt().item() * 255,
        training_count=len(ids),
        training_digest=hashlib.sha256(json.dumps(pairs).encode()).hexdigest(),
    )


def fit_energy(decode: Decode, source: str) -> dict:
    """Match aggregate horizontal gradient energy on 128 training images using a closed-form scalar."""
    pairs, target, codes = calibration_set(source)
    ids = [row for _, row in pairs]
    sums = torch.zeros(4, device="cuda", dtype=torch.float64)
    for start in range(0, len(ids), 4):
        samples = ids[start : start + 4]
        means = torch.as_tensor(codes[samples], device="cuda", dtype=torch.float32)
        truth = torch.as_tensor(target[samples], device="cuda").permute(0, 3, 1, 2).float() / 255
        pixels = decode(means)
        a = gradient(pixels)
        b = gradient(detail(pixels))
        sums += torch.stack(
            ((b * b).mean(), (a * b).mean(), (a * a).mean(), gradient(truth).square().mean())
        )
    quadratic, linear, energy, desired = (sums / (len(ids) / 4)).tolist()
    delta = linear**2 + quadratic * (desired - energy)
    if quadratic < 1e-12 or delta < 0:
        raise ValueError("No real-valued energy calibration")
    strength = (delta**0.5 - linear) / quadratic
    return dict(
        strength=strength,
        training_ratio=(energy / desired) ** 0.5,
        training_count=len(ids),
        training_digest=hashlib.sha256(json.dumps(pairs).encode()).hexdigest(),
    )


def load(
    number: int,
    checkpoint: str,
    precision: str,
    energy: bool,
    graph: bool,
    phase: bool = False,
    settings: dict | None = None,
    fuse_preview: bool = False,
    optimized: bool = False,
    fused_context: bool = False,
    fused_rgb: bool = False,
    float8: bool = False,
) -> tuple[Decode, dict]:
    """Load the chosen frozen decoder, calibrating all optional knobs before opening Axis."""
    trial = load_run(PHASE / "runs" / f"run_{number:04d}.py")
    plan = trial.plan
    weights = load_file(plan.output() / "checkpoints" / f"{checkpoint}.safetensors")
    if fused_rgb and not fused_context:
        raise ValueError("Direct RGB requires --fused-context")
    if float8 and (not optimized or fused_context):
        raise ValueError("Use --graph --optimized with a flow predictor for --float8")
    if fused_context and not optimized:
        raise ValueError("Use --optimized for fused context")
    if optimized:
        if not graph or fuse_preview or phase or energy or precision != "bfloat16":
            raise ValueError("Use --optimized --graph with BF16 and no other runtime correction")
        from stdev.vaes.taiga import build

        sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "pipelines" / "taiga"))
        from export import network

        architecture, options, weights = network(plan, weights)
        model = build(dict(architecture=architecture, source=plan.source, network=options))
    else:
        model = plan.build(initialize=False)
    model.load_state_dict(weights, strict=True)
    del weights
    for field, value in (settings or {}).items():
        if (
            not hasattr(model, field)
            or field not in {"noise", "calls", "correction", "shift"}
            or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid {field} override for {plan.architecture}")
        if field == "calls" and (not isinstance(value, int) or value < 1):
            raise ValueError("Expected a positive number of velocity calls")
        if (field == "noise" and value < 0) or (field == "shift" and value <= 0):
            raise ValueError((field, value))
        setattr(model, field, value)
        if field == "noise" and hasattr(model, "temperature"):
            model.temperature.fill_(value)
    model.eval().requires_grad_(False).to(
        device="cuda", dtype=getattr(torch, precision), memory_format=torch.channels_last
    )
    summary = plan.output() / "training.json"
    if not summary.exists() and checkpoint.startswith("minute_"):
        summary = plan.output() / "checkpoints" / (checkpoint.removesuffix("_ema") + ".json")
    training = json.loads(summary.read_text())
    duration, updates = progress(training, checkpoint)
    backend = "tile_v1" if plan.architecture == "pyramid_v1" else plan.architecture
    render = importlib.import_module(backend).decode
    info = dict(
        name=plan.name,
        source=plan.source,
        reference=False,
        weights=f"Taiga {plan.name} {checkpoint} {precision}",
        label=f"#{number:04d} {plan.label}",
        effort=plan.effort,
        training_seconds=duration,
        steps=updates,
        parameters=sum(p.numel() for p in model.parameters()),
        sampler="direct",
        precision=precision,
        graph=graph,
    )

    def raw(codes: Tensor) -> Tensor:
        """FP32 CUDA normalized codes [B,C,h,w] to nominal [0,1] FP32 RGB [B,3,H,W]."""
        return render(model, codes, core=0)

    single = raw
    if fuse_preview:
        from stdev.pipelines.taiga.preview import FastPreview

        if phase or energy:
            raise ValueError("Use an unmodified preview for fused inference")
        single = FastPreview(model)
        info.update(fused=True, sampler="direct, fused preview")
    if hasattr(model, "noise"):
        if graph and (phase or energy):
            raise ValueError("Captured stochastic inference requires the unmodified readout")
        sampler = "fixed RF readout"
        if hasattr(model, "calls"):
            sampler = f"{model.calls} calls, shift {model.shift}, correction {model.correction}"
        info.update(noise=model.noise, sampler=sampler)
    if phase:
        offset, selection = fit_period(raw, plan.source)
        period = selection["period"]
        info.update(
            phase_correction=selection, sampler=info["sampler"] + f", {period}px correction"
        )

        def debiased(codes: Tensor) -> Tensor:
            """FP32 normalized [B,C,h,w] means to RGB [B,3,H,W] with a fitted periodic offset removed."""
            pixels = raw(codes)
            values = pixels.unflatten(-2, (-1, period)).unflatten(-1, (-1, period))
            return (values - offset).reshape_as(pixels)

        single = debiased
    if energy:
        unsharpened = single
        fit = fit_energy(unsharpened, plan.source)
        info.update(calibration=fit, sampler=info["sampler"] + f", luma gain {fit['strength']:.3f}")

        def corrected(codes: Tensor) -> Tensor:
            """FP32 normalized [B,C,h,w] means to RGB [B,3,H,W] plus a fitted luma correction."""
            pixels = unsharpened(codes)
            return torch.add(pixels, detail(pixels), alpha=fit["strength"])

        single = corrected
    if graph:
        shape = (1, 24, 64, 64) if plan.source == "h3" else (1, 32, 128, 128)
        example = torch.zeros(shape, device="cuda", dtype=torch.float32)
        if optimized:
            from stdev.pipelines.taiga.accelerated import capture_optimized

            if float8:
                from stdev.pipelines.taiga.accelerated import accelerated_model
                from stdev.pipelines.taiga.float8 import calibrate, specialize

                locations, _, means = calibration_set(plan.source)
                training = torch.from_numpy(means[[row for _, row in locations[:8]]])
                base = accelerated_model(model)
                scales = calibrate(base, training)
                reduced = specialize(base, "all", scales)
                replay = CudaDecoder(
                    reduced.decode, example, noise_scale=model.noise, native_stride=model.stride
                )
                info.update(
                    float8=True,
                    precision="bfloat16 + E4M3",
                    projection_calibration=dict(count=8, seed=14303, scales=scales),
                )
            else:
                replay = capture_optimized(
                    model, example, fused_context=fused_context, fused_rgb=fused_rgb
                )
            if fused_context:
                info.update(fused_context=True)
            if fused_rgb:
                info.update(fused_rgb=True, fresh_rgb=replay.final_projection is not None)
            info.update(optimized=True)
        elif hasattr(model, "noise"):
            replay = CudaDecoder(model.decode, example, noise_scale=model.noise)
        else:
            replay = CudaDecoder(single, example)
        info.update(
            graph_mib=replay.resident_bytes / 2**20,
            graph_pool_mib=replay.pool_bytes / 2**20,
        )
        return split(replay, 1), info
    return split(single, 2 if hasattr(model, "noise") else 4), info


def measure(
    decode: Decode,
    info: dict,
    folder: Path,
    before: int,
    time_only: bool = False,
    paired: str | None = None,
    fidelity: bool = False,
) -> dict:
    """Use the same native cache, seeds, warmup, metric implementation and timing as the primary benchmark."""
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / ("timing.json" if time_only else "metrics.json")
    if path.exists():
        raise FileExistsError(path)
    resident = (torch.cuda.memory_allocated() - before) / 2**20
    metadata = json.loads((AXIS / f"{info['source']}.json").read_text())
    assert metadata["sha256"] == DIGEST
    codes = torch.from_numpy(np.load(AXIS / f"{info['source']}.npy", mmap_mode="c"))
    if len(codes) != 1000:
        raise ValueError(AXIS)
    evaluator = None
    if not time_only:
        evaluator = build_fid_evaluator(
            ImageBenchmarkSet(AXIS, ()), BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024
        )
    row = dict(
        dataset=AXIS.name,
        count=len(codes),
        seed=917,
        hff=None,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        weights_mib=resident,
        **info,
    )
    row.update(timing(decode, codes, False))
    print(
        row["name"],
        row["latency_ms"],
        "ms",
        row["workspace_mib"],
        "MiB",
        info.get("calibration"),
        flush=True,
    )
    if paired:
        sys.path.insert(0, str(Path(__file__).parent))
        from confirm import DESTINATION, publish, replay

        destination = DESTINATION / AXIS.name
        destination.mkdir(parents=True, exist_ok=True)
        if (destination / (paired + ".json")).exists():
            raise FileExistsError(paired)
        start = time.monotonic()
        pixels = torch.from_numpy(np.load(AXIS / "rgb.npy", mmap_mode="c"))
        scores, arrays = replay(
            decode, pixels, codes, evaluator, row["seed"], examples=folder, fidelity=fidelity
        )
        row.update(scores, seconds=time.monotonic() - start)
        row["paired_name"] = paired
        publish(destination, paired, arrays, row | dict(name=paired, trial=row["name"]))
    elif not time_only:
        row.update(evaluate(decode, codes, folder, False, evaluator))
    row["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    print({key: value for key, value in row.items() if key != "times_ms"}, flush=True)
    write(path, row)
    return row


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=int)
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument(
        "--precision", choices=("float16", "bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--fuse-preview", action="store_true")
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument("--fused-context", action="store_true")
    parser.add_argument("--fused-rgb", action="store_true")
    parser.add_argument("--float8", action="store_true")
    parser.add_argument("--noise", type=float)
    parser.add_argument("--calls", type=int)
    parser.add_argument("--shift", type=float)
    parser.add_argument("--correction", type=float)
    parser.add_argument("--energy", action="store_true")
    parser.add_argument("--phase", action="store_true")
    parser.add_argument("--time-only", action="store_true")
    parser.add_argument("--fidelity", action="store_true")
    parser.add_argument(
        "--paired", action="store_true", help="Keep ordered features and per-image diagnostics"
    )
    parser.add_argument("--repeat")
    args = parser.parse_args()
    if args.time_only and args.paired:
        parser.error("Paired features require the full benchmark")
    if args.fidelity and not args.paired:
        parser.error("Use --paired to keep the full-reference distances")
    for tag in (args.checkpoint, args.repeat):
        if tag is not None and (not tag or tag in (".", "..") or Path(tag).name != tag):
            parser.error("Choose a simple checkpoint or repeat name")
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.manual_seed(917)
    trial = load_run(PHASE / "runs" / f"run_{args.run:04d}.py")
    folder = trial.plan.output() / "benchmark"
    if args.checkpoint != "model":
        folder = folder / args.checkpoint
    variant = [args.precision]
    settings = {
        key: getattr(args, key)
        for key in ("noise", "calls", "shift", "correction")
        if getattr(args, key) is not None
    }
    variant.extend(f"{key}{value}" for key, value in settings.items())
    if args.phase:
        variant.append("phase")
    if args.energy:
        variant.append("energy")
    if args.fuse_preview:
        variant.append("fused")
    if args.fused_context:
        variant.append("context")
    if args.fused_rgb:
        variant.append("rgb")
    if args.float8:
        variant.append("float8")
    if args.optimized:
        variant.append("optimized")
    if args.graph:
        variant.append("graph")
    if args.repeat:
        variant.append(args.repeat)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    decode, record = load(
        args.run,
        args.checkpoint,
        args.precision,
        args.energy,
        args.graph,
        args.phase,
        settings,
        args.fuse_preview,
        args.optimized,
        args.fused_context,
        args.fused_rgb,
        args.float8,
    )
    key = "_".join(variant)
    paired = f"{trial.plan.name}_{args.checkpoint}_{key}_917" if args.paired else None
    measure(decode, record, folder / key, before, args.time_only, paired, args.fidelity)


if __name__ == "__main__":
    main()
