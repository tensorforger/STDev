"""Train an independent short DiT on the frozen posterior means of a single AR10 model."""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    DEV_DIRECTORY,
    MODELS_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
    research_run_directory,
)

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(PHASE / "learnability"))
sys.path.insert(0, str(PHASE))
from benchmark import reference
from common import write_json
from flow import SECONDS, STEPS, UPDATES, Probe, denoising, generate, model_for, pack
from scores import (
    DATASET,
    evaluate_layers,
    evaluate_photos,
    evaluation_reference,
    extract,
    network,
    render_sheet,
)

ROOT = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba" / "learnability"
DEV = DEV_DIRECTORY / "ar10_rgba"
PREVIOUS = (
    RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / "learnability" / "quick" / "0133" / "metrics.json"
)


def identity(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def vae_for(name: str, smoke: bool = False) -> tuple[nn.Module, str]:
    """Load an immutable VAE or a short-run smoke checkpoint."""
    if name == "ming":
        path = (
            MODELS_DIRECTORY
            / "Ming-Image-0.2-Design"
            / "vae"
            / "diffusion_pytorch_model.safetensors"
        )
        return reference(name), identity(path)
    if name == "full":
        path = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
        return reference("0133"), identity(path)
    assert re.fullmatch(r"[0-9]{4}", name)
    experiment = load_run(PHASE / "runs" / f"run_{name}.py")
    directory = experiment.directory(smoke)
    return experiment.load(smoke), identity(directory / "checkpoints" / "model.pt")


def source(folder: Path, smoke: bool) -> tuple[np.ndarray, torch.Tensor]:
    """All views of RGB(A) images [N,H,W,3 or 4] uint8 and matching [N] classes on CUDA."""
    layers = folder.name == DATASET
    values = np.load(folder / ("rgba.npy" if layers else "rgb.npy"), mmap_mode="c")
    images = values.reshape(-1, *values.shape[2:])
    labels = torch.from_numpy(np.load(folder / "labels.npy")).long().repeat(len(values))
    assert len(images) == len(labels)
    if smoke:
        count = 32 if folder.parent == TRAINING_DATA_DIRECTORY else 8
        selected = torch.cat([torch.where(labels == i)[0][:count] for i in labels.unique()])
        images = images[selected.numpy()]
        labels = labels[selected]
    return images, labels.cuda()


@torch.no_grad()
def encode(model: nn.Module, images: np.ndarray, channels: int) -> torch.Tensor:
    """[N,128,128,3 or 4] uint8 to [N,C,16,16] FP32 train or test means."""
    result = []
    for start in range(0, len(images), 64):
        pixels = (
            torch.from_numpy(images[start : start + 64]).cuda().permute(0, 3, 1, 2).float() / 255
        )
        if pixels.size(1) == 3:
            pixels = torch.cat((pixels, torch.ones_like(pixels[:, :1])), 1)
        means = model.encode(pixels.contiguous(memory_format=torch.channels_last))[:, :channels, 0]
        result.append(means.float())
    codes = torch.cat(result)
    assert codes.shape == (len(images), channels, 16, 16) and codes.isfinite().all()
    return codes


@torch.no_grad()
def prepare(model: nn.Module, task: str, smoke: bool, color_only: bool) -> tuple[dict, dict]:
    """Encode train and evaluation views with train-only channel statistics."""
    start = time.monotonic()
    name = DATASET if task == "layers" else "ar09_imagenette_128"
    if color_only:
        assert task == "photo" and model.separate
    channels = 32 if color_only else model.latent_channels
    train_folder = TRAINING_DATA_DIRECTORY / name
    test_folder = BENCHMARK_DATA_DIRECTORY / name
    train, labels = source(train_folder, smoke)
    test, classes = source(test_folder, smoke)
    raw = encode(model, train, channels)
    deviation, center = torch.std_mean(raw, (0, 2, 3), keepdim=True)
    mask = deviation < 1e-6
    scale = torch.where(mask, torch.ones_like(deviation), deviation)
    tokens = pack((raw - center) / scale).bfloat16()
    del raw
    valid = encode(model, test, channels)
    validation = pack((valid - center) / scale).bfloat16()
    fixed = None
    if color_only:
        fixed = model.encode(torch.ones((1, 4, 128, 128), device="cuda"))[:, 32:, 0]
    meta = dict(
        channels=channels,
        train_sha256=identity(train_folder / "manifest.json"),
        test_sha256=identity(test_folder / "manifest.json"),
        train=len(labels),
        test=len(classes),
        center=center.flatten().tolist(),
        scale=scale.flatten().tolist(),
        constant=torch.where(mask.flatten())[0].tolist(),
        prepare_seconds=time.monotonic() - start,
    )
    print(
        "prepared",
        name,
        len(labels),
        len(classes),
        channels,
        round(meta["prepare_seconds"], 2),
        "s",
        flush=True,
    )
    return dict(
        raw_validation=valid,
        training=tokens,
        validation=validation,
        labels=labels,
        classes=classes,
        center=center,
        scale=scale,
        fixed=fixed,
    ), meta


@torch.no_grad()
def decode(model: nn.Module, latents: torch.Tensor, fixed: torch.Tensor | None) -> torch.Tensor:
    """Raw [N,C,16,16] codes and optional [1,A,16,16] constants to [N,128,128,4] host bytes."""
    rendered = []
    for values in latents.split(64):
        if fixed is not None:
            values = torch.cat([values, fixed.expand(len(values), -1, -1, -1)], dim=1)
        pixels = model.decode(values.unsqueeze(2)).float()
        assert pixels.isfinite().all()
        rendered.append(pixels.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu())
    return torch.cat(rendered).contiguous()


@torch.no_grad()
def evaluate(
    data: dict,
    meta: dict,
    vae: nn.Module,
    task: str,
    folder: Path,
    plots: Path,
    tag: str,
    key: str,
    checkpoint: Path,
    seed: int,
    smoke: bool,
    real: dict | None,
    sample_seed: int = 810,
) -> dict:
    """Run the same class permutation and sampling schedule for all channel budgets."""
    started = time.monotonic()
    model = model_for(4 * meta["channels"], seed).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.cuda()
    permutation = torch.randperm(len(data["classes"]), generator=torch.Generator().manual_seed(710))
    classes = data["classes"][permutation.cuda()]
    standardized = generate(model, classes, seed=sample_seed)
    generated = standardized * data["scale"] + data["center"]
    values = decode(vae, generated, data["fixed"])
    file = folder / (key + "_features.pt")
    sheet = plots / (tag + "-" + key + ".png")
    if task == "photo":
        results = evaluate_photos(values, classes, file, sheet, tag)
    else:
        features = extract(values, classes, network("cuda"))
        torch.save(features, file)
        render_sheet(sheet, values, classes, "AR10   /   " + tag)
        if smoke:
            pixels, labels = source(BENCHMARK_DATA_DIRECTORY / DATASET, True)
            validation = extract(torch.from_numpy(pixels), labels, network("cuda"))
            results = evaluate_layers(validation, features)
        else:
            assert real is not None
            results = evaluate_layers(real, features)
    results.update(
        denoising=denoising(model, data["classes"], data["validation"], meta["channels"]),
        sampling_seed=sample_seed,
        steps=STEPS,
        seconds=time.monotonic() - started,
    )
    if key == "matched":
        torch.save(dict(latents=generated.cpu(), labels=classes.cpu()), folder / "predictions.pt")
    print(
        "probe",
        task,
        tag,
        key,
        {
            k: round(results[k], 6)
            for k in (
                "fid",
                "kid",
                "alpha_fid",
                "alpha_kid",
                "leakage",
                "class_accuracy",
                "seconds",
            )
            if k in results
        },
        flush=True,
    )
    return results


def run(
    name: str,
    task: str,
    seed: int,
    smoke: bool,
    smoke_weights: bool,
    color_only: bool,
    seconds: int,
    updates: int,
) -> None:
    vae, weights = vae_for(name, smoke_weights)
    vae.eval().requires_grad_(False)
    suffix = name + ("-rgb" if color_only else "")
    if (seconds, updates) != (SECONDS, UPDATES):
        suffix += f"-{seconds}s-{updates}u"
    root = DEV / "smoke_generation" if smoke else ROOT
    folder = root / task / str(seed) / suffix
    folder.mkdir(exist_ok=True, parents=True)
    if not smoke and (folder / "metrics.json").exists():
        record = json.loads((folder / "metrics.json").read_text())
        assert record["weights"] == weights and record["seed"] == seed and record["task"] == task
        print("reusing completed", folder)
        return
    plots = (DEV / "images" / "generation" if not smoke else folder / "plots") / task / str(seed)
    data, meta = prepare(vae, task, smoke, color_only)
    torch.cuda.empty_cache()
    real = (
        evaluation_reference(BENCHMARK_DATA_DIRECTORY / DATASET)
        if task == "layers" and not smoke
        else None
    )
    record = dict(
        vae=name,
        task=task,
        seed=seed,
        weights=weights,
        smoke=smoke,
        hff=None,
        posterior="mean",
        dtype="bf16",
        data=meta,
    )
    raw_validation = data.pop("raw_validation")
    if task == "layers" and not smoke:
        pixels = decode(vae, raw_validation, data["fixed"])
        features = extract(pixels, data["classes"], network("cuda"))
        record["reconstruction"] = evaluate_layers(real, features)
        print(
            "clean layers",
            name,
            record["reconstruction"]["fid"],
            record["reconstruction"]["alpha_fid"],
            flush=True,
        )
        del pixels, features
    del raw_validation
    torch.cuda.empty_cache()
    trainer = Probe(data.pop("training"), data.pop("labels"), seed)
    record["training"] = trainer.run(folder, smoke, updates, seconds)
    del trainer
    torch.cuda.empty_cache()
    if seed == 910 and PREVIOUS.exists():
        previous = json.loads(PREVIOUS.read_text())
        if meta["channels"] == 32:
            assert previous["initial_sha256"] == record["training"]["initial"]
        if not smoke and task == "photo" and updates == UPDATES:
            assert previous["draw"] == record["training"]["points"]["matched"]["draw"]
    record["results"] = {}
    evaluated = {}
    for key in ("matched", "timed"):
        point = record["training"]["points"][key]
        checkpoint = folder / point["ema_file"]
        if checkpoint not in evaluated:
            evaluated[checkpoint] = evaluate(
                data, meta, vae, task, folder, plots, suffix, key, checkpoint, seed, smoke, real
            )
        record["results"][key] = evaluated[checkpoint]
    record["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    write_json(folder / "metrics.json", record)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("task", choices=["photo", "layers"])
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-weights", action="store_true")
    parser.add_argument("--color-only", action="store_true")
    parser.add_argument("--seconds", type=int, default=SECONDS)
    parser.add_argument("--updates", type=int, default=UPDATES)
    args = parser.parse_args()
    if args.smoke_weights:
        assert args.smoke
    with torch.cuda.stream(torch.cuda.Stream()):
        run(
            args.name,
            args.task,
            args.seed,
            args.smoke,
            args.smoke_weights,
            args.color_only,
            args.seconds,
            args.updates,
        )


if __name__ == "__main__":
    main()
