"""Measure constant RGB bias on saved examples and estimate a latent offset using only 4KLSDB pairs."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file, save_file

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

PHASE = "ar11_ayvae"
ROOT = RESEARCH_DIRECTORY / PHASE / "runs"
DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "color_shift"
SEED = 719
COUNT = 128
TRAIN = 96
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(Path(__file__).parent))
from interface import DATA, Pairs
from texture import SUITE, read_pixels


def folder_for(name: str, checkpoint: str, effort: int) -> Path:
    if len(name) != 4 or not name.isdecimal() or effort not in (20, 5):
        raise ValueError((name, effort))
    if checkpoint not in ("minute_02", "minute_05", "minute_15", "minute_25", "minute_27", "model"):
        raise ValueError(checkpoint)
    return DESTINATION / f"{name}_{checkpoint}_e{effort}"


def bias_summary(errors: torch.Tensor) -> dict:
    """Summarize [B,3,H,W] generated minus reference RGB in [-1,1], with bias in byte units."""
    means = errors.mean((-1, -2))
    squared = errors.square().mean()
    global_mean = means.mean(0)
    return dict(
        psnr=(-10 * errors.square().mean((1, 2, 3)).log10()).mean().item(),
        mse=squared.item(),
        image_offsets=means.square().mean().item(),
        global_offset=global_mean.square().mean().item(),
        block_offsets=functional.avg_pool2d(errors, 32).square().mean().item(),
        rgb_bias=(global_mean * 255).tolist(),
    )


def stored(name: str, checkpoint: str, effort: int) -> dict:
    run = load_run(ROOT / f"run_{name}.py")
    directory = run.directory() / "benchmark"
    if checkpoint != "model":
        directory /= f"early_{checkpoint[-2:]}_e{effort}"
    measured = json.loads((directory / "metrics.json").read_text())
    if measured["settings"]["weights"] != checkpoint:
        raise ValueError(directory)
    target = read_pixels(BENCHMARK_DATA_DIRECTORY / SUITE / "ground_truth")
    predictions = read_pixels(directory / f"images_{effort}")
    return bias_summary(predictions - target)


def fit(errors: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Estimate a [1,32,1,1] offset on the first TRAIN examples of raw [B,32] spatial mean target minus output."""
    train = errors[:TRAIN]
    validation = errors[TRAIN:]
    bias = train.mean(0, keepdim=True)
    before = validation.square().mean(1)
    after = (validation - bias).square().mean(1)
    return bias[:, :, None, None].contiguous(), dict(
        rms_offset=bias.square().mean().sqrt().item(),
        initial_mean_mse=before.mean().item(),
        adjusted_mean_mse=after.mean().item(),
        images_improved=int((before > after).sum()),
        split_discrepancy=(train[::2].mean(0) - train[1::2].mean(0)).square().mean().sqrt().item(),
    )


@torch.no_grad()
def calibrate(name: str, checkpoint: str, effort: int) -> dict:
    """Run the raw one-step compact model on the CPU and fit one constant residual bias per channel."""
    start = time.monotonic()
    folder = folder_for(name, checkpoint, effort)
    run = load_run(ROOT / f"run_{name}.py")
    module = sys.modules[run.get_name()]
    if run.steps != 1 or run.source != "low" or effort not in run.efforts:
        raise ValueError(name)
    weights = run.directory() / "checkpoints" / f"{checkpoint}.safetensors"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    network = module.extract(effort, load_file(weights)).eval().requires_grad_(False)
    endpoint = effort in getattr(module, "ENDPOINT_EFFORTS", ())
    pairs = Pairs("low", SEED)
    indices = pairs.random.choice(20000, COUNT, replace=False)
    stats = load_file(DATA / "low.safetensors")
    random = torch.Generator().manual_seed(SEED)
    errors = []

    def read(key: str, batch: np.ndarray) -> torch.Tensor:
        """[B] indices to CPU FP32 raw [B,32,H,W] means."""
        maps = pairs.arrays[key]
        return torch.from_numpy(np.stack([maps[i // 629][i % 629] for i in batch])).float()

    for batch in np.split(indices, COUNT // 4):
        source = (read("low", batch) - stats["center"]) / stats["scale"]
        base = functional.interpolate(source, scale_factor=2, mode="bilinear", align_corners=False)
        noise = torch.randn(base.shape, generator=random)
        estimate = network.velocity(
            noise, torch.ones(len(batch)), network.source_encoder(source), base
        )
        residual = estimate if endpoint else noise - estimate
        output = base * stats["scale"] + stats["center"] + residual * stats["residual"]
        errors.append((read("ay", batch) - output).mean((-1, -2)))
    bias, errors = fit(torch.cat(errors))
    folder.mkdir(exist_ok=True, parents=True)
    save_file(dict(bias=bias), folder / "offset.safetensors")
    record = dict(
        parent=name,
        checkpoint=checkpoint,
        effort=effort,
        sha256=digest,
        examples=COUNT,
        training=TRAIN,
        seed=SEED,
        indices=indices.tolist(),
        seconds=time.monotonic() - start,
        validation=errors,
    )
    (folder / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--effort", type=int, default=5)
    parser.add_argument("--checkpoint", default="model")
    parser.add_argument("--fit", action="store_true")
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    folder_for(arguments.run, arguments.checkpoint, arguments.effort)
    function = calibrate if arguments.fit else stored
    result = function(arguments.run, arguments.checkpoint, arguments.effort)
    result.pop("indices", None)
    print(arguments.run, arguments.checkpoint, json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
