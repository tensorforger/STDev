"""Evaluate the same 0133 posterior, upscaler and class DiT with each frozen-code decoder."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.benchmark.latent_upscale import OUTPUT_PIXEL_SIZE
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import VALIDATION, decode, encode, get_vae, pixels, rgb, write_json
from frozen_curve import payload, read
from frozen_generation import setup
from late_detail import energy, sample
from metrics import Evaluator, boundary
from patch_effect import FeatureRecorder
from prepare import weights_digest
from protocol import SUITE, Experiment
from response_controls import BASE, digest, directory, signature
from response_swap import folder
from steppe_codes import ROOT as PREDICTIONS
from steppe_codes import archived, checkpoint, codes

EXPERIMENT = Experiment(BASE, False)
ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "distill"
IMAGES = DEV_DIRECTORY / "ar09_vae" / "images" / "distill"
TEMP = DEV_DIRECTORY / "ar09_vae" / "distill"
DIT = TEMP / "generated.pt"


def verify(name: str) -> dict:
    """Compare every frozen FP32 encoder weight with the original local KVAE."""
    path = directory(name) / "checkpoints" / "model.pt"
    base = directory(BASE) / "checkpoints" / "model.pt"
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    reference = torch.load(base, map_location="cpu", weights_only=True, mmap=True)
    encoder = signature(data, "encoder.")
    assert encoder == signature(reference, "encoder.")
    assert all(
        torch.equal(value, reference[k]) for k, value in data.items() if k.startswith("encoder.")
    )
    decoder = signature(data, "decoder.")
    if int(name) >= 148:
        trained = read(directory(name) / "train.json")
        assert trained["final_encoder"] == encoder == trained["initial_encoder"]
        assert trained["final_decoder"] == decoder != trained["initial_decoder"]
        assert trained["seconds"] >= 1800
        assert trained["parent_weights"] == digest(
            directory(trained["parent"]) / "checkpoints" / "model.pt"
        )
        assert set(k.split(".")[0] for k in data) == {"encoder", "decoder"}
    return dict(encoder=encoder, decoder=decoder, weights=digest(path))


@torch.no_grad()
def cache() -> None:
    """Replay the 3,925 held-out generations once and verify against the archived predictions."""
    _, settings, data, point = setup(BASE, 5)
    latents, classes, _, dit = sample(BASE)
    prior = read(folder(BASE) / "metrics.json")
    assert payload(latents.cpu()) == prior["codes"] and dit == settings["dit"] == prior["dit"]
    assert point["samples"] == 3925 and classes.shape == (3925,)
    DIT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            settings=settings,
            codes=latents.cpu(),
            labels=classes.cpu(),
            validation=data["validation"][:64],
        ),
        DIT.with_suffix(".tmp"),
    )
    DIT.with_suffix(".tmp").replace(DIT)
    print("verified", dit, prior["codes"], flush=True)


@torch.no_grad()
def generation(name: str, model: torch.nn.Module, evidence: dict, smoke: bool) -> None:
    """Score identical Imagenette samples after checking that 64 real encodes also agree."""
    data = torch.load(DIT, map_location="cpu", weights_only=True, mmap=True)
    prior = read(folder(BASE) / "metrics.json")
    assert payload(data["codes"]) == prior["codes"] and data["settings"]["dit"] == prior["dit"]
    actual = encode(model, rgb(pixels(VALIDATION)[0, :64])).cpu()
    torch.testing.assert_close(actual, data["validation"], atol=0, rtol=0)
    if smoke:
        images = decode(model, data["codes"][:64].cuda())
        assert images.shape == (64, 3, 128, 128) and images.isfinite().all()
        return
    target = ROOT / "generation" / name
    target.mkdir(exist_ok=True, parents=True)
    evaluator = Evaluator()
    images = []
    for batch in data["codes"].split(64):
        pixels_out = decode(model, batch.cuda())
        evaluator.update(pixels_out)
        images.append(pixels_out.mul(255).round().byte().permute(0, 2, 3, 1).cpu())
    image = torch.cat(images).contiguous()
    result = evaluator.compute(data["labels"].cuda(), target / "features.pt")
    result.update(boundary(image))
    result.update(
        **data["settings"],
        vae=name,
        weights=weights_digest(name),
        codes=prior["codes"],
        rgb=payload(image),
        power=energy(image).tolist(),
        verification=evidence,
    )
    if name in (BASE, "0144"):
        previous = read(folder(name) / "metrics.json")
        assert previous["rgb"] == result["rgb"] and abs(previous["fid"] - result["fid"]) < 1e-4
    np.save(target / "samples.npy", image.numpy())
    write_json(target / "metrics.json", result)
    print(name, "DiT", result["fid"], result["kid"], result["class_accuracy"], flush=True)


@torch.no_grad()
def steppe(name: str, model: torch.nn.Module, evidence: dict, smoke: bool) -> None:
    """Evaluate native stored Axis 2× predictions using the original 0133 sampler protocol."""
    _, settings = checkpoint(EXPERIMENT)
    if smoke:
        reference = archived(EXPERIMENT)
        assert reference["indices"][:8] == list(range(8))
        check = model.decode(reference["predicted"][:4].cuda().unsqueeze(2))
        assert check.shape == (4, 3, 1024, 1024) and check.isfinite().all()
        return
    predicted = codes(EXPERIMENT)
    dataset = ImageBenchmarkSet(SUITE.dataset_directory, (), 1000)
    assert list(dataset.sample_names) == [f"{i:04d}" for i in range(1000)]
    target = ROOT / "steppe" / name
    target.mkdir(parents=True, exist_ok=True)
    psnr = []
    truth = np.load(SUITE.statistics_directory / "rgb.npy", mmap_mode="r")

    def render(indices: torch.Tensor) -> torch.Tensor:
        """Map [B] Axis positions to unclipped CUDA FP32 RGB [B,3,1024,1024] on the unit scale."""
        inputs = predicted[indices].cuda()
        output = torch.cat([model.decode(chunk.unsqueeze(2)).float() for chunk in inputs.split(4)])
        known = torch.from_numpy(truth[indices.numpy()]).cuda().permute(0, 3, 1, 2).float() / 255
        rendered = output.clamp(0, 1).mul(255).round() / 255
        errors = (rendered.double() - known.double()).square().mean((1, 2, 3)).clamp_min(1e-12)
        psnr.extend((-10 * errors.log10()).tolist())
        return output

    evaluator = build_fid_evaluator(dataset, SUITE.statistics_directory, OUTPUT_PIXEL_SIZE)
    recorder = FeatureRecorder(evaluator)
    quality = evaluate_quality(render, dataset, evaluator, OUTPUT_PIXEL_SIZE, target / "images", 32)
    recorder.finish(len(predicted), target / "patch_features.npy")
    assert abs(float(np.mean(psnr)) - quality["psnr"]) < 1e-5
    settings.update(
        name=f"ar09_distill_0133_{name}",
        decoder=name,
        verification=evidence,
        reference_predictions=read(PREDICTIONS / "0133.json")["sha256"],
    )
    if name in (BASE, "0144"):
        control = (
            EXPERIMENT.output / "benchmark"
            if name == BASE
            else ROOT.parent / "responses" / "steppe" / name
        )
        previous = read(control / "metrics.json")["quality"]
        for metric, value in quality.items():
            assert abs(previous[metric] - value) < 1e-5
    write_json(target / "per_image.json", dict(sample_names=dataset.sample_names, psnr=psnr))
    write_json(target / "metrics.json", dict(settings=settings, quality=quality))
    print(name, "Steppe", quality, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", choices=("generation", "steppe"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.cache:
        cache()
    for name in args.names:
        started = time.monotonic()
        evidence = verify(name)
        model = get_vae(name).eval().requires_grad_(False)
        if args.only != "steppe":
            generation(name, model, evidence, args.smoke)
        if args.only != "generation":
            steppe(name, model, evidence, args.smoke)
        print("done", name, round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    main()
