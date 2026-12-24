"""Test how much the global descriptor helps on fixed, nontraining regions of 4KLSDB."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)
from stdev.pipelines.vae.producer import thumbnail

DIRECTORY = BENCHMARK_DATA_DIRECTORY / "taiga_4klsdb_tail"
PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "context"


def prepare() -> None:
    """Use only the final tail after the 20,000 training candidates, with duplicate checks."""
    path = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_20k"
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    final = np.load(path / "031.npy", mmap_mode="r")
    training = set()
    with ThreadPoolExecutor(10) as pool:
        for index in range(32):
            images = np.load(path / f"{index:03d}.npy", mmap_mode="r")[: 20000 - 629 * index]
            training.update(digest.digest() for digest in pool.map(hashlib.sha256, images))
        axis = np.load(BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_taiga" / "rgb.npy", mmap_mode="r")
        features = np.stack(list(pool.map(thumbnail, axis)))
        features = np.concatenate((features, features[:, :, ::-1])).reshape(2000, -1)
        tail = final[20000 - 629 * 31 :]
        similarities = (
            np.stack(list(pool.map(thumbnail, tail))).reshape(len(tail), -1) @ features.T
        ).max(1)
        selected = []
        for i, image in enumerate(tail):
            digest = hashlib.sha256(image).digest()
            if digest not in training and similarities[i] < 0.95:
                selected.append(i)
                training.add(digest)
        np.save(DIRECTORY / "rgb.npy", tail[selected])
        (DIRECTORY / "index.json").write_text(json.dumps([i + 20000 for i in selected]))
        print("retained", len(selected), "of", len(tail), flush=True)
    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
    from encode_ar12 import Encoder, encode

    for name in ("h3", "flux"):
        encode(Encoder(name), DIRECTORY / "rgb.npy", DIRECTORY / f"{name}.npy", len(selected))


def scores(pixels: Tensor, truth: Tensor) -> list[Tensor]:
    """Per-picture PSNR, color and absolute error [B] for two [B,3,H,W] RGB batches in [0,1]."""
    error = pixels.clamp(0, 1) - truth
    return [
        -10 * error.square().mean((1, 2, 3)).log10(),
        255 * error.mean((2, 3)).abs().mean(1),
        255 * error.abs().mean((1, 2, 3)),
    ]


def probe(number: int, weights: str) -> None:
    """Hold the local receptive field fixed while changing only the full-frame descriptor."""
    run = load_run(PHASE / "runs" / f"run_{number:04d}.py")
    model = run.plan.build(initialize=False)
    checkpoint = run.plan.output() / "checkpoints" / f"{weights}.safetensors"
    model.load_state_dict(load_file(checkpoint), strict=True)
    model.requires_grad_(False).eval().to(
        device="cuda", memory_format=torch.channels_last, dtype=torch.bfloat16
    )
    latents = np.load(DIRECTORY / f"{run.source}.npy", mmap_mode="r")
    targets = np.load(DIRECTORY / "rgb.npy", mmap_mode="r")
    if len(latents) != len(targets) or not 2 <= len(latents) <= 128:
        raise ValueError(DIRECTORY)
    names = ("full", "center", "different_image")
    metrics = {key: [] for key in names}
    for start in range(0, len(latents), 4):
        codes = torch.tensor(latents[start : start + 4], device="cuda", dtype=torch.bfloat16)
        codes = codes.contiguous(memory_format=torch.channels_last)
        other = (start + np.arange(len(codes)) + 1) % len(latents)
        alternate = torch.tensor(latents[other], device="cuda", dtype=torch.bfloat16)
        actual = targets[start : start + 4, 384:640, 384:640]
        truth = torch.tensor(actual, device="cuda").permute(0, 3, 1, 2).float() / 255
        center = codes[
            ...,
            384 // model.stride : 640 // model.stride,
            384 // model.stride : 640 // model.stride,
        ]
        for key, context in zip(names, (codes, center, alternate), strict=True):
            outputs = model(codes, context)
            pixels = outputs[..., 384:640, 384:640].float() * 0.5 + 0.5
            metrics[key].append(torch.stack(scores(pixels, truth), 1))
    averages = {k: torch.cat(v).mean(0).tolist() for k, v in metrics.items()}
    entry = dict(
        name=run.get_name(),
        source=run.source,
        count=len(latents),
        weights=weights,
        metrics=["psnr", "color_bias", "mae"],
        averages=averages,
    )
    print(json.dumps(entry), flush=True)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / f"{run.get_name()}_{weights}.json").write_text(json.dumps(entry, indent=2) + "\n")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("numbers", nargs="*", type=int)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--weights", default="model")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    for number in args.numbers:
        probe(number, args.weights)


if __name__ == "__main__":
    main()
