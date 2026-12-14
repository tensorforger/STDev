"""Decode identical 0133 Steppe predictions with each compatible decoder on Axis v1 1k."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.benchmark.latent_upscale import OUTPUT_PIXEL_SIZE
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(Path(__file__).parent))
from color_steps import CONDITIONS
from color_steps import measure as color_steps
from frozen_curve import PAIRS, ROOT, read, verify
from observation import Observation
from patch_effect import FeatureRecorder, compare, score
from protocol import SUITE, Experiment, get_vae, write_json
from seams import gradient_profile, phase_profile, summarize
from steppe_codes import ROOT as CACHE
from steppe_codes import archived, checkpoint, codes

BASE = "0133"
EXPERIMENT = Experiment(BASE, False)
ORIGINAL = EXPERIMENT.output / "benchmark"
OUTPUT = ROOT / "steppe"


@torch.no_grad()
def benchmark(name: str, smoke: bool) -> None:
    start = time.monotonic()
    cv2.setNumThreads(1)
    _, settings = checkpoint(EXPERIMENT)
    identity = verify(name) if name != BASE else {}
    vae = get_vae(name).eval().requires_grad_(False)
    previous = read(ORIGINAL / "per_image.json")
    if smoke:
        subset = archived(EXPERIMENT)
        assert subset["indices"][:8] == list(range(8))
        predicted = subset["predicted"][:8]
    else:
        predicted = codes(EXPERIMENT)
    count = len(predicted)
    dataset = ImageBenchmarkSet(SUITE.dataset_directory, (), count)
    assert list(dataset.sample_names) == previous["sample_names"][:count]
    ground_truth = np.load(SUITE.statistics_directory / "rgb.npy", mmap_mode="r")
    observation = Observation(count)
    per_image_psnr = []
    gradient_errors, phase_errors = [], []
    steps_by_image = []

    def predict(indices: torch.Tensor) -> torch.Tensor:
        """Map [B] CPU Axis row numbers to [B,3,1024,1024] RGB with nominal range [0,1]."""
        codes_batch = predicted[indices].cuda()
        observation.latents(indices, codes_batch)
        pixels = torch.cat([vae.decode(part.unsqueeze(2)).float() for part in codes_batch.split(4)])
        truth = (
            torch.from_numpy(ground_truth[indices.numpy()]).cuda().permute(0, 3, 1, 2).float() / 255
        )
        quantized = pixels.clamp(0, 1).mul(255).round().div(255)
        mse = (quantized.double() - truth.double()).square().mean((1, 2, 3)).clamp_min(1e-12)
        per_image_psnr.extend((10 * torch.log10(1 / mse)).tolist())
        gradient_errors.append(gradient_profile(quantized - truth, 8).cpu())
        phase_errors.append(phase_profile(quantized - truth, 8).cpu())
        steps_by_image.append(color_steps(quantized, truth).cpu())
        observation.pixels(indices, quantized, truth)
        return pixels

    if smoke:
        predict(torch.arange(8))
        observation.pool.shutdown(wait=True)
        if name == BASE:
            np.testing.assert_allclose(per_image_psnr, previous["psnr"][:8], rtol=0, atol=1e-6)
        print(name, "first eight mean PSNR", np.mean(per_image_psnr), flush=True)
        return
    destination = OUTPUT / name
    destination.mkdir(parents=True, exist_ok=True)
    evaluator = build_fid_evaluator(dataset, SUITE.statistics_directory, OUTPUT_PIXEL_SIZE)
    recorder = FeatureRecorder(evaluator)
    quality = evaluate_quality(
        predict, dataset, evaluator, OUTPUT_PIXEL_SIZE, destination / "images", 32
    )
    recorder.finish(count, destination / "patch_features.npy")
    observation.finish(destination)
    assert len(per_image_psnr) == count == 1000
    assert abs(float(np.mean(per_image_psnr)) - quality["psnr"]) < 1e-5
    computed = dict(
        psnr=per_image_psnr,
        step_masks=CONDITIONS,
        color_steps=torch.cat(steps_by_image).tolist(),
        seams=summarize(torch.cat(gradient_errors), torch.cat(phase_errors)),
    )
    if name == BASE:
        expected = read(ORIGINAL / "metrics.json")["quality"]
        for key, value in quality.items():
            np.testing.assert_allclose(value, expected[key], atol=1e-5, rtol=0, err_msg=key)
        np.testing.assert_allclose(computed["psnr"], previous["psnr"], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(computed["color_steps"], previous["color_steps"])
    for key in ["latent_mse_hr", "standardized_latent_mse_hr"]:
        quality[key] = float(np.mean(previous[key]))
    write_json(destination / "per_image.json", {**previous, **computed})
    settings.update(
        name=f"ar09_steppe_{BASE}_decoder_{name}",
        decoder=name,
        encoder_verification=identity,
        predictions=read(CACHE / f"{BASE}.json")["sha256"],
        elapsed=time.monotonic() - start,
    )
    write_json(destination / "metrics.json", dict(settings=settings, quality=quality))
    print(name, quality, settings["elapsed"], flush=True)


def paired(name: str) -> None:
    reference = score(BASE, 120)
    second = score(f"{BASE}_{name}", 120, OUTPUT / name)
    compare(reference, second)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=[BASE, *PAIRS[BASE]])
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.score:
        paired(args.name)
    else:
        benchmark(args.name, args.smoke)


if __name__ == "__main__":
    main()
