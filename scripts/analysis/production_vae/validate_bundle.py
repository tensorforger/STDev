"""Validate a packaged VAE with independent workers for the expensive diagnostics."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as distributed

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY, MODELS_DIRECTORY
from stdev.pipelines.vae.alpha import TeacherPair, load_pair
from stdev.pipelines.vae.engine import initialize
from stdev.pipelines.vae.evaluation import axis
from stdev.pipelines.vae.layer_evaluation import Opaque, native
from stdev.pipelines.vae.model import verify_file
from stdev.pipelines.vae.selection import write_json
from stdev.training.run_paths import training_run_paths
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

sys.path.insert(0, str(Path(__file__).parent))
import opacity
import performance
import preview
import replay

TASKS = ("native", "rgb", "layers", "speed", "fades", "responses", "tiles", "preview")


def branch_controls(codec: SteppeRGBAVAE, root: Path) -> None:
    """Measure changes to color and opacity separately on the same held-out composites."""
    previous = load_pair("0133", "0042").to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    for label, color, alpha, oracle in (
        ("rgb_with_0042", codec.model.rgb, previous.alpha, False),
        ("0133_with_alpha", previous.rgb, codec.model.alpha, False),
        ("rgb_with_true_alpha", codec.model.rgb, codec.model.alpha, True),
    ):
        model = TeacherPair(color, alpha).requires_grad_(False).eval()
        native(model, root / "controls" / label, label, 0, oracle=oracle)


def distributed_checks(codec: SteppeRGBAVAE, root: Path, tasks: tuple[str, ...]) -> None:
    """Recompute the selected Axis scores and optional controls from the deployed checkpoint."""
    initialize()
    teacher = codec.preset == "teacher"
    identity = codec.metadata["weights"]["rgb" if teacher else "decoder"]
    model = codec.model.rgb if teacher else Opaque(codec.model)
    step, label = identity["step"], identity["weights"]
    try:
        if "controls" in tasks and teacher:
            branch_controls(codec, root)
        if "axis" not in tasks:
            return
        measured = axis(model, root / "axis", label, step, record_patches=True)
        paths = training_run_paths(identity["run"])
        directory = paths.root / "evaluations" / f"step_{step:09d}_{label}"
        if (directory / "metrics.json").exists():
            saved = json.loads((directory / "metrics.json").read_text())["quality"]
            for name, value in measured.items():
                if abs(value - saved[name]) > 1e-5:
                    raise ValueError(f"{name} changed after export from {saved[name]} to {value}")
    finally:
        if distributed.is_initialized():
            distributed.destroy_process_group()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--rgb-probe", default="vae_rgb_dit_v1")
    parser.add_argument("--layer-probe", default="vae_alpha_dit_v1")
    available = ("axis", *TASKS)
    parser.add_argument("--tasks", nargs="+", choices=("controls", *available), default=available)
    args = parser.parse_args()
    rank, count = int(os.getenv("LOCAL_RANK", 0)), int(os.getenv("LOCAL_WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.manual_seed(0)
    file = EXPORTS_DIRECTORY / args.bundle
    record = json.loads(file.with_suffix(".json").read_text())
    verify_file(file, record["sha256"])
    codec = SteppeRGBAVAE(file)
    root = BENCHMARK_OUTPUTS_DIRECTORY / "steppe_vae" / file.stem
    root.mkdir(exist_ok=True, parents=True)
    settings = root / "settings.json"
    if settings.exists() and json.loads(settings.read_text())["sha256"] != record["sha256"]:
        raise ValueError(f"{root} already contains results from a different bundle")
    if rank == 0:
        write_json(
            settings,
            dict(
                sha256=record["sha256"],
                file=file.name,
                weights=record["weights"],
                dtype="bf16",
                sampler="posterior mean",
                hff=None,
                rgb_probe=args.rgb_probe,
                layer_probe=args.layer_probe,
            ),
        )
    actions = dict(
        native=lambda: opacity.full(codec, root),
        speed=lambda: performance.speed(codec, root),
        tiles=lambda: performance.locality(codec, root),
        preview=lambda: preview.evaluate(codec, root, args.layer_probe),
        fades=lambda: opacity.fade_test(codec, root),
        responses=lambda: opacity.responses(codec, root),
        rgb=lambda: replay.rgb_replay(codec, root, args.rgb_probe),
        layers=lambda: replay.layer_replay(codec, root, args.layer_probe),
    )
    if "controls" in args.tasks and codec.preset != "teacher":
        raise ValueError("Branch exchanges require the two independent teacher decoders")
    if "axis" in args.tasks or "controls" in args.tasks:
        distributed_checks(codec, root, tuple(args.tasks))
    independent = tuple(item for item in args.tasks if item in TASKS)
    jobs = independent[rank::count]
    if count == 4 and independent == TASKS:
        jobs = (
            ("native",),
            ("rgb", "responses"),
            ("layers", "fades"),
            ("speed", "tiles", "preview"),
        )[rank]
    for key in jobs:
        started = time.monotonic()
        print("Starting", rank, key, flush=True)
        actions[key]()
        torch.cuda.empty_cache()
        print("Completed", rank, key, round(time.monotonic() - started, 2), flush=True)


if __name__ == "__main__":
    main()
