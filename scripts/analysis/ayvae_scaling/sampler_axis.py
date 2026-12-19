"""Score one AyVAE sampler on full Axis with the production seed, noise slots and decoder."""

import argparse
import time
from functools import partial
from pathlib import Path

import cv2
import torch
from torch.utils.tensorboard import SummaryWriter

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.hff.immerkaer import estimate_immerkaer
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_CACHE_DIRECTORY, MODELS_DIRECTORY
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor, visual
from stdev.pipelines.ayvae.pretrain.config import AXIS, RUN, TEACHER_HASH, write_json
from stdev.pipelines.ayvae.pretrain.selection import selection
from stdev.pipelines.ayvae.sampling import sample
from stdev.training.run_paths import training_run_paths


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=RUN)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument(
        "--visual", action="store_true", help="Also save the 30 fixed inspection cases"
    )
    parser.add_argument("--weights", choices=("raw", "ema"), default="ema")
    parser.add_argument("--calls", type=int, required=True)
    parser.add_argument("--shift", type=float, required=True)
    parser.add_argument("--correction", type=float, required=True)
    parser.add_argument("--target-hff", action="store_true")
    parser.add_argument("--guidance", type=float, default=1.0)
    args = parser.parse_args()
    paths = training_run_paths(args.run_name)
    if args.snapshot is None:
        args.snapshot = paths.snapshots / (
            "hour_48.safetensors" if args.run_name == RUN else "final.safetensors"
        )
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    sampler = partial(sample, calls=args.calls, shift=args.shift, correction=args.correction)
    network = Predictor(args.snapshot, args.weights, sampler=sampler)
    info = network.metadata
    name = f"{args.snapshot.stem}_{args.weights}_{args.calls}_{args.shift:g}_{args.correction:g}"
    if args.target_hff:
        name += f"_hff_cfg{args.guidance:g}"
    elif args.guidance != 1:
        raise ValueError("Non-unit CFG requires --target-hff")
    dest = ANALYSIS_OUTPUTS_DIRECTORY / args.run_name / f"sampler_{info['step']}" / f"{name}.json"
    if dest.exists():
        raise FileExistsError(dest)
    dataset = ImageBenchmarkSet(AXIS, (), 1000)
    if len(dataset) != 1000:
        raise ValueError("Full Axis requires 1000 pairs")

    def predict(indices: torch.Tensor) -> torch.Tensor:
        """CPU [B] Axis indices to [B,3,1024,1024] RGB in [0,1] units before clipping."""
        if args.target_hff:
            images = dataset.load_pixels(
                dataset.ground_truth_directory, [dataset.sample_names[i] for i in indices.tolist()]
            )
            hff = estimate_immerkaer(images).reshape(len(indices))
            network.sampler = partial(sampler, hff_value=hff, guidance=args.guidance)
        return network(indices)

    start = time.monotonic()
    evaluator = build_fid_evaluator(dataset, BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024)
    scores = evaluate_quality(predict, dataset, evaluator, 1024, None, 0)
    settings = dict(
        dataset=AXIS.name,
        weights=args.weights,
        step=info["step"],
        active_hours=info["seconds"] / 3600,
        sampler="corrected Euler" if args.correction else "Euler",
        calls=args.calls,
        shift=args.shift,
        correction=args.correction,
        hff="target" if args.target_hff else "null",
        guidance=args.guidance,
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
        panel = paths.benchmarks / name / "visual" / args.weights
        panel.mkdir(parents=True, exist_ok=True)
        examples = selection(paths)
        with SummaryWriter(str(paths.tensorboard / "inspection" / name)) as writer:
            results = visual(predict, dataset, panel, examples, writer, args.weights, info["step"])
        write_json(panel / "metrics.json", dict(**results, **settings, samples=len(examples)))


if __name__ == "__main__":
    main()
