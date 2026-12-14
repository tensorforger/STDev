"""Evaluate the matched Steppe upscalers with the standard Axis v1 1k 2× protocol."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.benchmark.latent_upscale import OUTPUT_PIXEL_SIZE, latent_predictor
from stdev.benchmark.profiling import measure_latency, measure_model_memory
from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
sys.path.insert(0, str(Path(__file__).parent))
from color_steps import CONDITIONS
from color_steps import measure as color_steps
from observation import Observation
from patch_effect import FeatureRecorder
from protocol import (
    ARCHITECTURE,
    SUITE,
    Experiment,
    architecture,
    file_digest,
    get_vae,
    scales,
    set_residual_scale,
    write_json,
)
from seams import gradient_profile, phase_profile, summarize


@torch.no_grad()
def benchmark(experiment: Experiment, minute: int, compile_smoke: bool) -> None:
    start = time.monotonic()
    cv2.setNumThreads(1)
    smoke = experiment.smoke
    stats = experiment.statistics()
    trained = json.loads((experiment.output / "train.json").read_text())
    assert (
        trained["statistics"] == stats
        and file_digest(ARCHITECTURE) == trained["controls"]["architecture"]
    )
    if minute == 120:
        weights = experiment.output / "model.safetensors"
        destination = experiment.output / "benchmark"
    else:
        assert not smoke
        weights = experiment.output / f"minute_{minute:02d}.safetensors"
        destination = experiment.output / f"benchmark_{minute:02d}"
    destination.mkdir(parents=True, exist_ok=True)
    module, run = architecture()
    set_residual_scale(module, stats)
    center, spread, _ = scales(stats, "cuda")
    latents = torch.randn(1, 32, 64, 64, device="cuda")

    def load_model() -> None:
        model = module.build_model()
        model.load_state_dict(load_file(weights))
        run.model = model.to("cuda", module.INFERENCE_DTYPE).eval().requires_grad_(False)

    def upscale(raw: torch.Tensor) -> torch.Tensor:
        """Raw LR [B,32,64,64] to raw HR [B,32,128,128] wrapper means via the AR03 residual sampler."""
        return run.upscale((raw.float() - center) / spread) * spread + center

    efficiency = measure_model_memory(
        load_model, lambda: run.single_forward(latents), 2 if smoke else 3
    )
    compile_model = not smoke or compile_smoke
    if compile_model:
        run.compile()
    single = measure_latency(
        lambda: run.single_forward(latents), 10 if compile_model else 0, 2 if smoke else 100
    )
    efficiency.update(latency_ms_mean=single["mean"], latency_ms_p95=single["p95"])
    vae = get_vae(experiment.name).eval().requires_grad_(False)

    def decode(raw: torch.Tensor) -> torch.Tensor:
        """Raw [B,32,128,128] means to unclamped [B,3,1024,1024] RGB on the [0,1] scale."""
        if len(raw) <= 4:
            return vae.decode(raw.unsqueeze(2)).float()
        return torch.cat([vae.decode(part.unsqueeze(2)).float() for part in raw.split(4)])

    end_to_end = measure_latency(
        lambda: decode(upscale(latents)), 3 if compile_model else 0, 2 if smoke else 20
    )
    efficiency["end_to_end_latency_ms_p95"] = end_to_end["p95"]
    if compile_model:
        torch._dynamo.reset()
    load_model()
    torch.cuda.empty_cache()

    dataset = ImageBenchmarkSet(SUITE.dataset_directory, (), experiment.evaluation_samples)
    high, low = experiment.maps(evaluation=True)
    dataset.latents = {"latents": torch.from_numpy(low), "latents_hr": torch.from_numpy(high)}
    errors = []
    normalized_errors = []
    per_image_psnr = []
    gradient_errors, phase_errors = [], []
    steps_by_image = []
    observation = Observation(len(dataset))
    ground_truth = np.load(SUITE.statistics_directory / "rgb.npy", mmap_mode="r")
    assert ground_truth.shape == (1000, 1024, 1024, 3)

    def predict(indices: torch.Tensor) -> torch.Tensor:
        """Axis indices [B] to RGB [B,3,1024,1024] on the [0,1] scale, with a second scaled error."""

        def track(raw: torch.Tensor) -> torch.Tensor:
            """Upscale the selected [B,32,64,64] batch, retaining raw [B,32,128,128] output coordinates."""
            predicted = upscale(raw)
            observation.latents(indices, predicted)
            target = dataset.latents["latents_hr"][indices].cuda()
            normalized_errors.extend(
                ((predicted - target) / spread).square().mean((1, 2, 3)).tolist()
            )
            return predicted

        pixels = latent_predictor(track, decode, dataset, SUITE, errors)(indices)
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

    statistics = destination / "smoke_stats" if smoke else SUITE.statistics_directory
    evaluator = build_fid_evaluator(dataset, statistics, OUTPUT_PIXEL_SIZE)
    recorder = FeatureRecorder(evaluator)
    quality = evaluate_quality(
        predict, dataset, evaluator, OUTPUT_PIXEL_SIZE, destination / "images", 32
    )
    recorder.finish(len(dataset), destination / "patch_features.npy")
    assert len(errors) == len(normalized_errors) == len(per_image_psnr) == len(dataset)
    assert abs(float(np.mean(per_image_psnr)) - quality["psnr"]) < 1e-5
    write_json(
        destination / "per_image.json",
        dict(
            sample_names=dataset.sample_names,
            psnr=per_image_psnr,
            step_masks=CONDITIONS,
            color_steps=torch.cat(steps_by_image).tolist(),
            latent_mse_hr=errors,
            standardized_latent_mse_hr=normalized_errors,
            seams=summarize(torch.cat(gradient_errors), torch.cat(phase_errors)),
        ),
    )
    quality["latent_mse_hr"] = float(np.mean(errors))
    quality["standardized_latent_mse_hr"] = float(np.mean(normalized_errors))
    settings = dict(
        name=f"ar09_steppe_{experiment.name}",
        vae=experiment.name,
        suite=SUITE.name,
        decoder=experiment.name,
        smoke=smoke,
        num_samples=len(dataset),
        minute=minute,
        seed=module.INFERENCE_SEED,
        sampler="Euler",
        steps=module.NUM_SAMPLING_STEPS,
        shift=module.SAMPLING_SIGMA_SHIFT,
        temperature=module.INITIAL_NOISE_SCALE,
        hff=False,
        weights=file_digest(weights),
        controls=trained["controls"],
        elapsed=time.monotonic() - start,
    )
    metrics = dict(settings=settings, quality=quality, efficiency=efficiency)
    write_json(destination / "metrics.json", metrics)
    observation.finish(destination)
    print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--minute", choices=(30, 60, 90, 120), type=int, default=120)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--compile-smoke", action="store_true")
    args = parser.parse_args()
    benchmark(Experiment(args.name, args.smoke), args.minute, args.compile_smoke)


if __name__ == "__main__":
    main()
