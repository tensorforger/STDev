"""Dispatch hourly visual panels and fixed-recipe Axis evaluations on the encoder device."""

import argparse
import fcntl
import json
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from safetensors import safe_open
from torch.utils.tensorboard import SummaryWriter

from stdev.benchmark.image_quality import (
    QUALITY_BATCH_SIZE,
    ImageBenchmarkSet,
    build_fid_evaluator,
    evaluate_quality,
    save_image,
)
from stdev.benchmark.metrics import roundtrip_errors
from stdev.paths import BENCHMARK_CACHE_DIRECTORY, BENCHMARK_OUTPUTS_DIRECTORY, MODELS_DIRECTORY
from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.pretrain.config import (
    AXIS,
    RUN,
    TEACHER,
    TEACHER_HASH,
    read_json,
    write_json,
)
from stdev.pipelines.ayvae.pretrain.selection import selection
from stdev.pipelines.ayvae.sampling import sample
from stdev.pipelines.ayvae.scaling import config
from stdev.training.run_paths import RunPaths, training_run_paths
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE


class Predictor:
    """Load just the requested network from the pinned BF16 snapshot."""

    def __init__(
        self, snapshot: Path, weights: str, *, sampler: Callable[..., torch.Tensor] = sample
    ) -> None:
        self.sampler = sampler
        with safe_open(snapshot, framework="pt", device="cpu") as tensors:
            self.metadata = json.loads(tensors.metadata()["steppe"])
            if self.metadata["teacher_sha256"] != TEACHER_HASH:
                raise ValueError("Unexpected teacher")
            self.statistics = {
                key[6:]: tensors.get_tensor(key).cuda()
                for key in tensors.keys()
                if key.startswith("stats.")
            }
            prefix = weights + "."
            state = {
                key[len(prefix) :]: tensors.get_tensor(key)
                for key in tensors.keys()
                if key.startswith(prefix)
            }
            scales = tuple(self.metadata["model_config"]["residual_std"])
            if any(k.startswith("conditioning.guidance_projection.") for k in state):
                from stdev.pipelines.ayvae.rf import GuidedAyUpscaler
                from stdev.pipelines.flux2.model import ModelConfig

                network = GuidedAyUpscaler(
                    ModelConfig(**{**self.metadata["model_config"], "residual_std": scales})
                )
            else:
                network = AyUpscaler(config(self.metadata["index"], scales))
            network.load_state_dict(state, strict=True, assign=True)
        self.model = network.to(
            device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
        ).eval()
        self.codec = SteppeRGBAVAE(TEACHER).model
        pixels = torch.ones(1, 1, 512, 512, device="cuda")
        self.alpha = self.codec.alpha.encode(pixels)[:, :, 0]
        self.low = torch.from_numpy(np.load(AXIS / "low_rgb.npy", mmap_mode="c"))

    def __call__(self, indices: torch.Tensor) -> torch.Tensor:
        """CPU indices [B] to decoded RGB [B,3,1024,1024] in [0,1] before clipping."""
        source = torch.cat(
            [self.low[indices].cuda(), self.alpha.expand(len(indices), -1, -1, -1)], 1
        )
        raw = self.sampler(self.model, source, self.statistics, indices.cuda() % QUALITY_BATCH_SIZE)
        prediction = torch.cat([self.codec.rgb.decode(part[:, :32, None]) for part in raw.split(4)])
        if prediction.shape != (len(indices), 3, 1024, 1024) or not prediction.isfinite().all():
            raise ValueError("Invalid RGB prediction")
        return prediction


def average(rows: list[dict]) -> dict[str, float]:
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("psnr", "low_res_mse", "chroma_ciede2000")
    }


def visual(
    predict: Callable[[torch.Tensor], torch.Tensor],
    data: ImageBenchmarkSet,
    directory: Path,
    selected: list[dict],
    writer: SummaryWriter,
    weights: str,
    step: int,
) -> dict[str, float]:
    """Predict CPU indices [B] as RGB [B,3,1024,1024] in [0,1] units and score the inspection subset."""
    samples = directory / "samples"
    details = directory / "details"
    samples.mkdir(parents=True, exist_ok=True)
    details.mkdir(parents=True, exist_ok=True)
    results = []
    for start in range(0, len(selected), QUALITY_BATCH_SIZE):
        rows = selected[start : start + QUALITY_BATCH_SIZE]
        names = [row["name"] for row in rows]
        pixels = (
            predict(torch.tensor([r["index"] for r in rows])).clamp(0, 1).mul(255).round().div(255)
        )
        truth = data.load_pixels(data.ground_truth_directory, names)
        low = data.load_pixels(data.low_resolution_directory, names)
        baseline = functional.interpolate(
            low, scale_factor=2, mode="bicubic", align_corners=False
        ).clamp(0, 1)
        full_mse = (pixels.double() - truth.double()).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnr = -10 * torch.log10(full_mse)
        mse, chroma = roundtrip_errors(pixels, low)
        for i, row in enumerate(rows):
            name = row["name"]
            results.append(
                dict(
                    **row,
                    psnr=psnr[i].item(),
                    low_res_mse=mse[i].item(),
                    chroma_ciede2000=chroma[i].item(),
                )
            )
            x, y = row["x"], row["y"]
            panel = torch.cat(
                [v[i, :, y - 128 : y + 128, x - 128 : x + 128] for v in (baseline, pixels, truth)],
                dim=2,
            )
            save_image(pixels[i], samples / f"{name}.png")
            save_image(panel, details / f"{name}.png")
            if not all(
                (folder / f"{name}.png").stat().st_size > 0 for folder in (samples, details)
            ):
                raise OSError("Image save failed")
            tag = f"details_{weights}/{row['category']}/{name}_{row['detail']}"
            writer.add_image(tag, panel.cpu(), step)
    categories = {
        category: average([row for row in results if row["category"] == category])
        for category in sorted({row["category"] for row in results})
    }
    write_json(directory / "images.json", dict(categories=categories, images=results))
    for category, metrics in categories.items():
        for name, value in metrics.items():
            writer.add_scalar(f"visual_class_{weights}/{name}/{category}", value, step)
    return average(results)


@torch.inference_mode()
def evaluate(paths: RunPaths, job: dict, snapshot: Path, check: str, weights: str) -> None:
    directory = paths.benchmarks / job["label"] / check / weights
    directory.mkdir(exist_ok=True, parents=True)
    output = directory / "metrics.json"
    if output.exists():
        return
    print("begin", job["label"], check, weights, flush=True)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    data = ImageBenchmarkSet(AXIS, (), 1000)
    predict = Predictor(snapshot, weights)
    step = job["step"]
    if predict.metadata["step"] != step or len(data) != 1000 or QUALITY_BATCH_SIZE != 8:
        raise ValueError("Snapshot step or Axis benchmark configuration mismatch")
    with SummaryWriter(str(paths.tensorboard / "evaluation")) as writer:
        if check == "visual":
            selected = selection(paths)
            count = len(selected)
            scores = visual(predict, data, directory, selected, writer, weights, step)
        elif check == "axis":
            count = len(data)
            evaluator = build_fid_evaluator(data, BENCHMARK_CACHE_DIRECTORY / AXIS.name, 1024)
            scores = evaluate_quality(predict, data, evaluator, 1024, None, 0)
            for baseline in ("oracle", "pixel_bicubic"):
                reference = read_json(
                    BENCHMARK_OUTPUTS_DIRECTORY
                    / AXIS.name
                    / f"reference_{baseline}"
                    / "metrics.json"
                )
                if reference.get("settings", {}).get("images") == count:
                    for key in scores:
                        writer.add_scalar(
                            f"axis_reference_{baseline}/{key}", reference["rows"][0][key], step
                        )
        else:
            raise ValueError(check)
        elapsed = time.monotonic() - start
        peak = torch.cuda.max_memory_allocated() / 2**30
        for metric, value in dict(
            **scores, seconds=elapsed, peak_gib=peak, active_hours=job["seconds"] / 3600
        ).items():
            writer.add_scalar(f"{check}_{weights}/{metric}", float(value), step)
    write_json(
        output,
        dict(
            **scores,
            dataset=AXIS.name,
            samples=count,
            weights=weights,
            step=step,
            active_hours=job["seconds"] / 3600,
            sampler="corrected Euler",
            calls=4,
            shift=1.25,
            correction=0.55,
            hff="null",
            seed=0,
            teacher_sha256=TEACHER_HASH,
            seconds=elapsed,
            peak_gib=peak,
        ),
    )
    print(
        "finished",
        job["label"],
        check,
        weights,
        scores,
        f"{elapsed:.1f}s {peak:.2f} GiB",
        flush=True,
    )


def process(paths: RunPaths, job_path: Path) -> None:
    job = read_json(job_path)
    snap = job_path.with_suffix(".safetensors")
    for check, weights in job["tasks"]:
        evaluate(paths, job, snap, check, weights)
        torch.cuda.empty_cache()
    write_json(paths.benchmarks / job["label"] / "done.json", dict(**job, finished=time.time()))
    job_path.unlink()
    snap.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=RUN)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    paths = training_run_paths(args.run_name)
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    selection(paths)
    with (paths.root / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        watch(paths, args.once)


def watch(paths: RunPaths, once: bool) -> None:
    while True:
        jobs = sorted((paths.root / "jobs").glob("*.json"), key=lambda job: job.stat().st_mtime_ns)
        if jobs:
            for job in jobs:
                process(paths, job)
        elif once or (paths.control / "drain").exists():
            return
        else:
            time.sleep(2)


if __name__ == "__main__":
    main()
