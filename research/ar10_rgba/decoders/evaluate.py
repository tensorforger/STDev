"""Evaluate alternate decoders on identical deterministic and generated latent maps."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import torch
from torch import nn

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
import transparent
from benchmark import evaluate_axis
from common import write_json
from flow import SECONDS, UPDATES, generate, model_for
from legacy import PHASE, hash_file
from pair import load_pair, verify_inputs
from probe import DATASET, decode
from probe import ROOT as PROBES
from scores import (
    evaluate_layers,
    evaluate_photos,
    evaluation_reference,
    extract,
    network,
    render_sheet,
)

sys.path.insert(0, str(PHASE / "steppe"))
from upscale import Replay, evaluate

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "decoder_swap"
IMAGES = DEV_DIRECTORY / "ar10_rgba" / "images" / "swaps"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def predictions(directory: Path, report: dict, key: str) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Get generator raw codes [N,C,16,16] on CUDA and matching [N] classes. Return a file digest."""
    matched = directory / "predictions.pt"
    base = torch.load(matched, map_location="cpu", weights_only=True)
    labels = base["labels"].cuda()
    snapshot = report["training"]["points"][key]["ema_file"]
    if snapshot == report["training"]["points"]["matched"]["ema_file"]:
        return base["latents"].cuda(), labels, hash_file(matched)
    assert key == "timed"
    extra = directory / "timed_predictions.pt"
    info = directory / "timed_predictions.json"
    provenance = dict(
        checkpoint=hash_file(directory / snapshot),
        labels=hash_file(matched),
        weights=report["weights"],
    )
    if extra.exists() and info.exists():
        record = read(info)
        assert record["source"] == provenance and hash_file(extra) == record["codes"]
        return (
            torch.load(extra, map_location="cpu", weights_only=True).cuda(),
            labels,
            record["codes"],
        )
    meta = report["data"]
    model = model_for(4 * meta["channels"], report["seed"])
    model.load_state_dict(torch.load(directory / snapshot, map_location="cpu", weights_only=True))
    model.cuda().eval()
    samples = generate(model, labels, seed=report["results"][key]["sampling_seed"])
    scale = torch.tensor(meta["scale"], device="cuda")[None, :, None, None]
    center = torch.tensor(meta["center"], device="cuda")[None, :, None, None]
    generated = samples * scale + center
    torch.save(generated.cpu(), extra)
    signature = hash_file(extra)
    write_json(info, dict(source=provenance, codes=signature))
    return generated, labels, signature


def generation(
    model: nn.Module,
    task: str,
    settings: dict,
    destination: Path,
    seed: int,
    seconds: int,
    updates: int,
    key: str,
) -> dict:
    """Score one decoder against a fixed EMA DiT sample population."""
    teacher = settings["teacher"]
    candidate = settings["candidate"]
    experiment = teacher
    if (seconds, updates) != (SECONDS, UPDATES):
        experiment += f"-{seconds}s-{updates}u"
    root = PROBES / task / str(seed) / experiment
    reference = read(root / "metrics.json")
    assert reference["weights"] == settings["teacher_weights"] and reference["task"] == task
    assert reference["data"]["channels"] == model.latent_channels
    raw, labels, signature = predictions(root, reference, key)
    assert raw.shape == (len(labels), model.latent_channels, 16, 16)
    record = dict(
        **settings,
        task=task,
        experiment=experiment,
        seed=seed,
        point=key,
        codes=signature,
        updates=reference["training"]["points"][key]["steps"],
        sampler="Euler",
        steps=reference["results"][key]["steps"],
        noise=reference["results"][key]["sampling_seed"],
    )
    path = destination / task / str(seed) / experiment / key
    output = path / "metrics.json"
    if output.exists():
        stored = read(output)
        assert stored["settings"] == record
        return stored["results"]
    path.mkdir(exist_ok=True, parents=True)
    images = decode(model, raw, None)
    IMAGES.mkdir(exist_ok=True, parents=True)
    tag = f"{experiment}-{candidate}-{task}-{seed}-{key}"
    sheet = IMAGES / (tag + ".png")
    if task == "layers":
        real = evaluation_reference(BENCHMARK_DATA_DIRECTORY / DATASET)
        features = extract(images, labels, network("cuda"))
        results = evaluate_layers(real, features)
        render_sheet(sheet, images, labels, tag)
        torch.save(features, path / "features.pt")
    else:
        results = evaluate_photos(images, labels, path / "features.pt", sheet, tag)
    if teacher == candidate or candidate == "rgb0133":
        for metric in ("fid", "alpha_fid", "leakage", "class_accuracy"):
            if metric in results:
                assert abs(results[metric] - reference["results"][key][metric]) < 2e-5, metric
    write_json(output, dict(settings=record, results=results))
    return results


def upscale(model: nn.Module, settings: dict, destination: Path, seed: int, key: str) -> dict:
    """Decode saved raw 2× predictions without a second run of the upscaler."""
    stage = "benchmark" if key == "timed" else "benchmark_matched"
    directory = (
        RESEARCH_OUTPUTS_DIRECTORY
        / "ar10_rgba"
        / "steppe"
        / "layers"
        / str(seed)
        / settings["teacher"]
        / stage
    )
    original = read(directory / "metrics.json")
    assert original["settings"]["weights"] == settings["teacher_weights"]
    raw = directory / "predictions.pt"
    record = dict(
        **settings,
        sampler="Euler",
        steppe=original["settings"]["steppe"],
        seed=seed,
        source=key,
        codes=hash_file(raw),
    )
    path = destination / "steppe" / str(seed) / key
    if (path / "metrics.json").exists():
        stored = read(path / "metrics.json")
        assert stored["settings"] == record
        return stored["rgba"]["metrics"]["native"]
    values = torch.load(raw, map_location="cpu", weights_only=True)
    assert values.shape == (2 * 1686, model.latent_channels, 32, 32)
    path.mkdir(exist_ok=True, parents=True)
    results = evaluate(Replay(model, values), path, record, False)
    return results["rgba"]["metrics"]["native"]


def reconstruction(model: nn.Module, settings: dict, destination: Path, smoke: bool) -> dict:
    """Apply the unmodified benchmark to a decoder assembled from two locally saved models."""
    info = dict(**settings, sampler="posterior mean", transparent=transparent.DIGEST, smoke=smoke)
    path = destination / ("smoke" if smoke else "reconstruction")
    output = path / "metrics.json"
    if output.exists() and not smoke:
        stored = read(output)
        assert stored["settings"] == info
        return stored
    path.mkdir(exist_ok=True, parents=True)
    record = dict(settings=info, parameters=sum(p.numel() for p in model.parameters()))
    record["rgba"] = transparent.evaluate(model, path, smoke=smoke)
    record.update(evaluate_axis(model, path, smoke))
    write_json(output, record)
    return record


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher")
    parser.add_argument("candidate")
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=("reconstruction", "layers", "photo", "steppe"),
        default=["reconstruction"],
    )
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--steppe-seed", type=int, default=0)
    parser.add_argument("--seconds", type=int, default=SECONDS)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--key", choices=("timed", "matched"), default="matched")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.smoke:
        assert args.tasks == ["reconstruction"]
    parent, model, settings = load_pair(args.teacher, args.candidate)
    settings["verified_inputs"] = verify_inputs(parent, model, args.smoke)
    del parent
    print(settings, flush=True)
    destination = ROOT / args.teacher / args.candidate
    for task in args.tasks:
        torch.cuda.empty_cache()
        if task == "reconstruction":
            result = reconstruction(model, settings, destination, args.smoke)
            row = {
                **result["rgba"]["metrics"]["native"],
                "axis": result["quality"].get("patch_fid"),
            }
        elif task == "steppe":
            row = upscale(model, settings, destination, args.steppe_seed, args.key)
        else:
            row = generation(
                model, task, settings, destination, args.seed, args.seconds, args.updates, args.key
            )
        print(
            args.candidate,
            task,
            {
                k: round(row[k], 6)
                for k in (
                    "composite_patch_fid",
                    "alpha_mae",
                    "edge_mae",
                    "axis",
                    "fid",
                    "alpha_fid",
                    "leakage",
                    "class_accuracy",
                )
                if row.get(k) is not None
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
