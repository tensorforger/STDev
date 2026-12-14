"""Cross the encoders and decoders on Axis and measure transfer of the fixed 0133 Steppe."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.benchmark.latent_upscale import OUTPUT_PIXEL_SIZE
from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(Path(__file__).parent))
from color_steps import CONDITIONS
from color_steps import measure as color_steps
from frozen_adaptation_axis import PairedGroundTruth, standard
from frozen_curve import ROOT as PREVIOUS
from frozen_curve import read
from observation import Observation
from patch_effect import FeatureRecorder, compare, score
from protocol import (
    SUITE,
    Experiment,
    architecture,
    get_vae,
    scales,
    set_residual_scale,
    write_json,
)
from response_controls import BASE, ROOT, START, TRIALS, directory, verify
from seams import gradient_profile, phase_profile, summarize
from steppe_codes import ROOT as CACHE
from steppe_codes import archived, checkpoint, codes

EXPERIMENT = Experiment(BASE, False)
ORIGINAL = EXPERIMENT.output / "benchmark"
RECONSTRUCTION = (
    "old_encoder",
    "old_decoder",
    "frozen_decoder",
    *(f"decoder_{n}" for n in TRIALS[1:]),
)
UPSCALE = ("steppe", "conditioned")
MODES = (*RECONSTRUCTION, *UPSCALE)


@torch.no_grad()
def crossed(name: str, mode: str, smoke: bool) -> None:
    """Evaluate one encoder with the other decoder in the unchanged reconstruction protocol."""
    start = time.monotonic()
    evidence = verify(name)
    source, renderer = {
        "old_encoder": (BASE, name),
        "old_decoder": (name, BASE),
        "frozen_decoder": (name, TRIALS[0]),
        **{f"decoder_{n}": (name, n) for n in TRIALS[1:]},
    }[mode]
    model = get_vae(renderer).eval().requires_grad_(False)
    model.encoder = get_vae(source).eval().requires_grad_(False).encoder
    count = 8 if smoke else 1000
    names = read(standard.DATASET_DIRECTORY / "manifest.json")["sample_names"][:count]
    assert names == [f"{i:04d}" for i in range(count)]
    dataset = PairedGroundTruth(standard.DATASET_DIRECTORY / "ground_truth", names)
    target = ROOT / mode / name
    torch.manual_seed(0)
    if smoke:
        pixels = dataset.load_pixels(names[:4])
        decoded = model.decode(model.encode(pixels)).clamp(0, 1).mul(255).round().div(255)
        values = -10 * (decoded.double() - pixels.double()).square().mean((1, 2, 3)).log10()
        if name == "0144":
            previous = read(directory(renderer) / "benchmark" / "per_image.json")
            np.testing.assert_allclose(values.cpu(), previous["psnr"][:4], rtol=0, atol=1e-6)
        print(name, mode, values.tolist(), flush=True)
        return
    quality, per_image = standard.evaluate_roundtrip(
        model, dataset, standard.STATISTICS_DIRECTORY, target / "images"
    )
    if name == "0144":
        previous = read(directory(renderer) / "benchmark" / "per_image.json")
        np.testing.assert_allclose(per_image["psnr"], previous["psnr"], rtol=0, atol=1e-6)
    settings = dict(
        encoder=source,
        decoder=renderer,
        verification=evidence,
        num_samples=count,
        dtype="torch.bfloat16",
        sampler="posterior mean",
        hff=None,
        elapsed=time.monotonic() - start,
    )
    write_json(target / "per_image.json", dict(sample_names=names, **per_image))
    write_json(target / "metrics.json", dict(settings=settings, quality=quality))
    print(mode, name, quality, settings["elapsed"], flush=True)


@torch.no_grad()
def upscale(name: str, mode: str, smoke: bool) -> None:
    """Decode 0133 predictions as-is, or recompute them from the new encoder at fixed sampler weights."""
    start = time.monotonic()
    cv2.setNumThreads(1)
    path, settings = checkpoint(EXPERIMENT)
    identity = verify(name)
    model = get_vae(name).eval().requires_grad_(False)
    previous = read(ORIGINAL / "per_image.json")
    if smoke:
        reference = archived(EXPERIMENT)
        assert reference["indices"][:8] == list(range(8))
        predicted = reference["predicted"][:8]
    else:
        predicted = codes(EXPERIMENT)
    count = len(predicted)
    dataset = ImageBenchmarkSet(SUITE.dataset_directory, (), count)
    assert list(dataset.sample_names) == previous["sample_names"][:count]
    ground = np.load(SUITE.statistics_directory / "rgb.npy", mmap_mode="r")
    high, low = (torch.from_numpy(a) for a in EXPERIMENT.maps(True))
    stats = EXPERIMENT.statistics()
    center, spread, _ = scales(stats, "cuda")
    if mode == "conditioned":
        module, run = architecture()
        set_residual_scale(module, stats)
        network = module.build_model()
        network.load_state_dict(load_file(path))
        run.model = network.to("cuda", module.INFERENCE_DTYPE).eval().requires_grad_(False)
    observation = Observation(count)
    output = ROOT / mode / name
    records = {
        k: []
        for k in (
            "psnr",
            "latent_mse_hr",
            "standardized_latent_mse_hr",
            "condition_change",
            "prediction_change",
        )
    }
    gradients, phases, transitions = [], [], []

    def predict(indices: torch.Tensor) -> torch.Tensor:
        """Map [B] CPU Axis positions to unclipped CUDA float [B,3,1024,1024] RGB on the [0,1] scale."""
        known = predicted[indices].cuda()
        original = low[indices].cuda()
        source = original
        sampled = known
        if mode == "conditioned":
            names = [dataset.sample_names[i] for i in indices.tolist()]
            small = dataset.load_pixels(dataset.low_resolution_directory, names)
            source = model.encode(small)[:, :, 0].float().contiguous()
            assert source.stride() == original.stride()
            sampled = run.upscale((source - center) / spread) * spread + center
            if name == "0144":
                torch.testing.assert_close(source, original, rtol=0, atol=0)
                torch.testing.assert_close(sampled, known, rtol=0, atol=0)
        error = sampled - high[indices].cuda()
        for key, z in (
            ("latent_mse_hr", error),
            ("standardized_latent_mse_hr", error / spread),
            ("condition_change", (source - original) / spread),
            ("prediction_change", (sampled - known) / spread),
        ):
            records[key].extend(z.square().mean((1, 2, 3)).tolist())
        observation.latents(indices, sampled)
        pixels = torch.cat([model.decode(chunk.unsqueeze(2)).float() for chunk in sampled.split(4)])
        truth = torch.from_numpy(ground[indices.numpy()]).cuda().permute(0, 3, 1, 2).float() / 255
        output = pixels.clamp(0, 1).mul(255).round().div(255)
        mse = (output.double() - truth.double()).square().mean((1, 2, 3)).clamp_min(1e-12)
        records["psnr"].extend((10 * torch.log10(1 / mse)).tolist())
        gradients.append(gradient_profile(output - truth, 8).cpu())
        phases.append(phase_profile(output - truth, 8).cpu())
        transitions.append(color_steps(output, truth).cpu())
        observation.pixels(indices, output, truth)
        return pixels

    if smoke:
        predict(torch.arange(8))
        observation.pool.shutdown(wait=True)
        print(name, mode, {k: np.mean(v) for k, v in records.items()}, flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    evaluator = build_fid_evaluator(dataset, SUITE.statistics_directory, OUTPUT_PIXEL_SIZE)
    recorder = FeatureRecorder(evaluator)
    quality = evaluate_quality(
        predict, dataset, evaluator, OUTPUT_PIXEL_SIZE, output / "images", 32
    )
    recorder.finish(count, output / "patch_features.npy")
    observation.finish(output)
    assert abs(float(np.mean(records["psnr"])) - quality["psnr"]) < 1e-5
    for key in ("latent_mse_hr", "standardized_latent_mse_hr"):
        if mode == "steppe" or name == "0144":
            np.testing.assert_array_equal(records[key], previous[key])
        quality[key] = float(np.mean(records[key]))
    for key in ("condition_change", "prediction_change"):
        quality[key + "_rms"] = float(np.mean(records[key]) ** 0.5)
    write_json(
        output / "per_image.json",
        dict(
            sample_names=dataset.sample_names,
            **records,
            step_masks=CONDITIONS,
            color_steps=torch.cat(transitions).tolist(),
            seams=summarize(torch.cat(gradients), torch.cat(phases)),
        ),
    )
    settings.update(
        name=f"ar09_{mode}_{BASE}_{name}",
        decoder=name,
        conditioning_encoder=name if mode == "conditioned" else BASE,
        latent_target_encoder=BASE,
        verification=identity,
        reference_predictions=read(CACHE / f"{BASE}.json")["sha256"],
        elapsed=time.monotonic() - start,
    )
    write_json(output / "metrics.json", dict(settings=settings, quality=quality))
    print(mode, name, quality, settings["elapsed"], flush=True)


def paired(name: str, mode: str) -> None:
    assert mode in UPSCALE
    other = score(
        f"{BASE}_{name}" if mode == "steppe" else f"{BASE}_{name}_lr", 120, ROOT / mode / name
    )
    compare(score(BASE, 120), other)
    compare(score(f"{BASE}_{START}", 120, PREVIOUS / "steppe" / START), other)
    if mode == "conditioned":
        compare(score(f"{BASE}_{name}", 120, ROOT / "steppe" / name), other)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=TRIALS)
    parser.add_argument("modes", nargs="+", choices=MODES)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for mode in args.modes:
        if args.score:
            paired(args.name, mode)
        elif mode in RECONSTRUCTION:
            crossed(args.name, mode, args.smoke)
        else:
            upscale(args.name, mode, args.smoke)
