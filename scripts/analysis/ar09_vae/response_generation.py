"""Separate changes to the decoder from changes to the distribution of its input codes."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import VALIDATION, decode, encode, get_vae, labels, write_json
from edges import measure
from frozen_curve import payload, read
from frozen_generation import setup
from late_detail import energy, sample
from metrics import Evaluator, boundary
from prepare import weights_digest
from quick_report import paired_results
from response_controls import BASE, ROOT, SCRATCH, START, TRIALS, digest, load, weights
from response_swap import folder, interference

DATA = SCRATCH / "generation.pt"
MODES = ("generation", "projected", "validation", "matched")
NAMES = (BASE, START, *TRIALS)


def standardized_change(old: torch.Tensor, new: torch.Tensor, spread: torch.Tensor) -> dict:
    """Compare two [N,32,16,16] raw code tensors in training SD units [1,32,1,1]."""
    diff = (old - new) / spread
    norms = diff.square().mean((1, 2, 3)).sqrt()
    return dict(
        pooled=float(diff.square().mean().sqrt()), mean=float(norms.mean()), by_image=norms.tolist()
    )


def distribution(raw: torch.Tensor, center: torch.Tensor, spread: torch.Tensor) -> dict:
    """Describe [N,32,16,16] codes after standardizing by [1,32,1,1] training moments."""
    z = (raw - center) / spread
    rms = z.square().mean().sqrt()
    gradients = torch.stack([z.diff(dim=axis).square().mean() for axis in (2, 3)]).mean().sqrt()
    matrix = z.permute(0, 2, 3, 1).flatten(0, 2)
    centered = matrix - matrix.mean(0)
    covariance = centered.T @ centered / (len(centered) - 1)
    values = torch.linalg.eigvalsh(covariance.double())
    assert values.min() > 0
    return dict(
        rms=float(rms),
        roughness=float(gradients / rms),
        bias_rms=float(matrix.mean(0).square().mean().sqrt()),
        min_std=float(matrix.std(0).min()),
        max_std=float(matrix.std(0).max()),
        participation=float(values.sum().square() / values.square().sum()),
        fourth=float((z / rms).pow(4).mean()),
    )


@torch.no_grad()
def prepare() -> None:
    """Recover exact DiT predictions, real validation codes and the predictions after one teacher roundtrip."""
    start = time.monotonic()
    _, settings, data, point = setup(BASE, 5)
    predictions, classes, _, dit = sample(BASE)
    assert dit == settings["dit"] and point["samples"] == 3925
    info = read(folder(BASE) / "metrics.json")
    assert payload(predictions.cpu()) == info["codes"]
    targets = labels(VALIDATION)
    permutation = torch.randperm(len(targets), generator=torch.Generator().manual_seed(710))
    assert torch.equal(targets[permutation], classes.cpu())
    validation = data["validation"][permutation].cuda()
    vae = get_vae(BASE).eval().requires_grad_(False)
    center = data["center"].cuda()
    spread = data["deviation"].cuda()
    recovered = {}
    diagnostics = {}
    for mode, codes in (("generation", predictions), ("validation", validation)):
        rendered = []
        encoded = []
        for batch in codes.split(64):
            image = decode(vae, batch)
            encoded.append(encode(vae, image))
            rendered.append(image.mul(255).round().byte().permute(0, 2, 3, 1).cpu())
        output = torch.cat(rendered)
        z = torch.cat(encoded)
        diagnostics[mode] = dict(
            distribution=distribution(codes, center, spread),
            cycle=standardized_change(codes, z, spread),
            codes=payload(codes.cpu()),
            rgb=payload(output),
        )
        if mode == "generation":
            assert diagnostics[mode]["rgb"] == info["rgb"]
            recovered["projected"] = z.cpu()
        recovered[mode] = codes.cpu()
    projected = recovered["projected"].cuda()
    diagnostics["projected"] = dict(
        distribution=distribution(projected, center, spread), codes=payload(projected.cpu())
    )
    stream = torch.Generator(device="cuda").manual_seed(42037)
    white = torch.randn(projected.shape, device="cuda", generator=stream)
    residual = (predictions - projected).square().mean((2, 3), keepdim=True).sqrt()
    white = white * (residual / white.square().mean((2, 3), keepdim=True).sqrt())
    matched = projected + white
    torch.testing.assert_close(
        (matched - projected).square().mean((2, 3), keepdim=True).sqrt(),
        residual,
        rtol=2e-6,
        atol=1e-6,
    )
    recovered["matched"] = matched.cpu()
    diagnostics["matched"] = dict(
        distribution=distribution(matched, center, spread), codes=payload(matched.cpu()), seed=42037
    )
    record = dict(settings=settings, diagnostics=diagnostics, seconds=time.monotonic() - start)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(**recovered, labels=classes.cpu(), **record), DATA.with_suffix(".tmp"))
    DATA.with_suffix(".tmp").replace(DATA)
    write_json(ROOT / "generation_controls.json", record)
    print("Fixed latents", settings["dit"], round(record["seconds"], 1), flush=True)
    for k, v in diagnostics.items():
        print(k, v["distribution"], v.get("cycle", {}).get("pooled"), flush=True)


def destination(name: str, mode: str) -> Path:
    return folder(name) if mode == "generation" else ROOT / mode / name


@torch.no_grad()
def render(name: str, mode: str) -> None:
    start = time.monotonic()
    evidence = read(ROOT / "generation_controls.json")
    data = torch.load(DATA, map_location="cpu", weights_only=True, mmap=True)
    assert (
        evidence["settings"] == data["settings"] and evidence["diagnostics"] == data["diagnostics"]
    )
    controls = data["settings"]
    assert controls["source"] == weights_digest(BASE)
    target = destination(name, mode)
    if mode == "generation" and name in (BASE, START):
        previous = read(target / "metrics.json")
        assert previous["codes"] == data["diagnostics"][mode]["codes"] and previous[
            "weights"
        ] == weights_digest(name)
        print(mode, name, "verified archived", previous["fid"])
        return
    target.mkdir(exist_ok=True, parents=True)
    codes = data[mode].cuda()
    assert payload(codes.cpu()) == data["diagnostics"][mode]["codes"]
    vae = get_vae(name).eval().requires_grad_(False)
    evaluator = Evaluator()
    images = []
    for batch in codes.split(64):
        pixels = decode(vae, batch)
        evaluator.update(pixels)
        images.append(pixels.mul(255).round().byte().permute(0, 2, 3, 1).cpu())
    image = torch.cat(images).contiguous()
    result = evaluator.compute(data["labels"].cuda(), target / "features.pt")
    result.update(boundary(image))
    result.update(
        **controls,
        mode=mode,
        vae=name,
        weights=weights_digest(name),
        codes=data["diagnostics"][mode]["codes"],
        rgb=payload(image),
        power=energy(image).tolist(),
        coherent_jumps=measure(image.numpy()),
        seconds=time.monotonic() - start,
    )
    if mode == "validation" and name == BASE:
        assert result["rgb"] == data["diagnostics"][mode]["rgb"]
    np.save(target / "samples.npy", image.numpy())
    write_json(target / "metrics.json", result)
    print(
        mode,
        name,
        round(result["fid"], 4),
        round(1000 * result["kid"], 3),
        round(100 * result["class_accuracy"], 3),
        round(result["seconds"], 1),
        flush=True,
    )


@torch.no_grad()
def stages(name: str) -> None:
    """Compare the two intermediate decoders on the same saved raw DiT predictions."""
    data = torch.load(DATA, map_location="cpu", weights_only=True, mmap=True)
    codes = data["generation"]
    prior = read(folder(BASE) / "metrics.json")
    assert payload(codes) == prior["codes"] and data["settings"]["dit"] == prior["dit"]
    for minute in (20, 40):
        vae = load(name, minute, device="cuda")
        evaluator = Evaluator()
        images = []
        for batch in codes.split(64):
            pixels = decode(vae, batch.cuda())
            evaluator.update(pixels)
            images.append(pixels.mul(255).round().byte().permute(0, 2, 3, 1).cpu())
        destination = ROOT / "trajectory" / f"dit_{name}_{minute}"
        destination.mkdir(exist_ok=True, parents=True)
        result = evaluator.compute(data["labels"].cuda(), destination / "features.pt")
        values = torch.cat(images).contiguous()
        top = float(energy(values)[:, -1].sum() / np.sum(np.array(prior["power"])[:, -1]))
        result.update(
            name=name,
            minute=minute,
            weights=digest(weights(name, minute)),
            samples=len(values),
            rgb=payload(values),
            codes=prior["codes"],
            dit=prior["dit"],
            power=top,
        )
        write_json(destination / "metrics.json", result)
        print(name, minute, round(result["fid"], 4), round(top, 4), flush=True)
        del evaluator, images, vae


def report(mode: str, names: list[str]) -> None:
    baseline = destination(BASE, mode)
    ref = read(baseline / "metrics.json")
    images = torch.from_numpy(np.load(baseline / "samples.npy", mmap_mode="c"))
    assert payload(images) == ref["rgb"]
    rows = {}
    summary = {}
    controls = read(ROOT / "generation_controls.json")
    for name in names:
        folder = destination(name, mode)
        item = read(folder / "metrics.json")
        assert item["weights"] == weights_digest(name)
        assert all(
            item[k] == ref[k]
            for k in ("dit", "parent", "codes", "samples", "sampling_seed", "steps")
        )
        assert item["codes"] == controls["diagnostics"][mode]["codes"]
        rendered = torch.from_numpy(np.load(folder / "samples.npy", mmap_mode="c"))
        assert item["rgb"] == payload(rendered)
        pixel = interference(images, rendered)
        top = np.asarray(item["power"]).sum(0) / np.asarray(ref["power"]).sum(0)
        rows[name] = dict(points=[item], features=folder / "features.pt")
        summary[name] = dict(
            pixel=pixel,
            power=top.tolist(),
            **{k: item[k] for k in ("fid", "kid", "class_accuracy", "boundary_vs_midpoint")},
        )
        print(
            mode,
            name,
            *(round(item[k], 5) for k in ("fid", "kid", "class_accuracy")),
            *(round(x, 4) for x in (top[-1], pixel["cosine"], pixel["full_error"])),
            flush=True,
        )
    write_json(ROOT / mode / "summary.json", summary)
    for reference in (BASE, START, "0145"):
        if reference in rows:
            paired_results(rows, reference, "paired", ROOT / mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "all", "stages", *MODES))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    assert all(n in NAMES for n in args.names)
    if args.mode == "prepare":
        prepare()
    elif args.mode == "stages":
        for name in args.names or TRIALS:
            stages(name)
    else:
        for mode in MODES if args.mode == "all" else (args.mode,):
            if args.report:
                report(mode, args.names or list(NAMES))
            else:
                for name in args.names or NAMES:
                    render(name, mode)
