"""Score one AyVAE sampler on full Axis with the production seed, noise slots and decoder."""

import argparse
import math
import time
from functools import partial
from pathlib import Path

import cv2
import torch
from torch.utils.tensorboard import SummaryWriter

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_CACHE_DIRECTORY, MODELS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor, visual
from stdev.pipelines.ayvae.pretrain.config import AXIS, RUN, TEACHER_HASH, read_json, write_json
from stdev.pipelines.ayvae.sampling import sample
from stdev.training.run_paths import training_run_paths


def transform(noise: torch.Tensor, mode: str) -> torch.Tensor:
    """Map Gaussian FP32 [B,48,128,128] to an alternative initial field of the same shape."""
    scale = math.sqrt(1 - 4 * math.exp(-2) / math.sqrt(2 * math.pi) + 3 * math.erfc(math.sqrt(2)))
    if mode == "clip":
        return noise.clamp(-2, 2)
    if mode == "unitclip":
        return noise.clamp(-2, 2) / scale
    if mode == "matched":
        return noise * scale
    if mode == "cool":
        return noise * 0.85
    if mode == "sphere":
        return noise * noise.square().mean(1, keepdim=True).rsqrt()
    if mode == "uniform":
        return math.sqrt(3) * torch.erf(noise / math.sqrt(2))
    if mode == "zero":
        return torch.zeros_like(noise)
    if mode == "normal":
        return noise
    raise ValueError(mode)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--run-name", default="ayvae_noise_v1_endpoint")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument(
        "--visual", action="store_true", help="Also save the 30 fixed inspection cases"
    )
    parser.add_argument("--weights", choices=("raw", "ema"), default="ema")
    parser.add_argument("--calls", type=int, required=True)
    parser.add_argument("--shift", type=float, required=True)
    parser.add_argument("--correction", type=float, required=True)
    args = parser.parse_args()
    paths = training_run_paths(args.run_name)
    if args.snapshot is None:
        args.snapshot = paths.snapshots / (
            "hour_48.safetensors" if args.run_name == RUN else "final.safetensors"
        )
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    sampler = partial(
        sample,
        initial_noise=partial(transform, mode=args.mode),
        calls=args.calls,
        shift=args.shift,
        correction=args.correction,
    )
    predict = Predictor(args.snapshot, args.weights, sampler=sampler)
    info = predict.metadata
    name = f"{args.snapshot.stem}_{args.weights}_{args.calls}_{args.shift:g}_{args.correction:g}"
    root = ANALYSIS_OUTPUTS_DIRECTORY / "q008" / args.mode
    dest = root / f"{name}.json"
    if dest.exists():
        raise FileExistsError(dest)
    dataset = ImageBenchmarkSet(AXIS, (), 1000)
    if len(dataset) != 1000:
        raise ValueError("Full Axis requires 1000 pairs")
    start = time.monotonic()
    evaluator = build_fid_evaluator(dataset, BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024)
    scores = evaluate_quality(predict, dataset, evaluator, 1024, None, 0)
    settings = dict(
        mode=args.mode,
        dataset=AXIS.name,
        weights=args.weights,
        step=info["step"],
        active_hours=info["seconds"] / 3600,
        sampler="corrected Euler" if args.correction else "Euler",
        calls=args.calls,
        shift=args.shift,
        correction=args.correction,
        hff="null",
        seed=0,
        teacher_sha256=TEACHER_HASH,
    )
    write_json(
        dest,
        dict(
            **scores,
            **settings,
            samples=len(dataset),
            seconds=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        ),
    )
    print(dest, scores, flush=True)
    if args.visual:
        panel = root / "visual"
        panel.mkdir(parents=True, exist_ok=True)
        examples = read_json(paths.benchmarks / "selection.json")["images"]
        with SummaryWriter(str(root / "tensorboard")) as writer:
            results = visual(predict, dataset, panel, examples, writer, args.weights, info["step"])
        write_json(panel / "metrics.json", dict(**results, **settings, samples=len(examples)))


if __name__ == "__main__":
    main()
