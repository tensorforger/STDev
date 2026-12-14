"""Measure how much of 0133's response to a latent edit a small decoder reproduces."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional

from stdev.paths import REPOSITORY_ROOT, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
sys.path.insert(0, str(Path(__file__).parent))
from frozen_curve import payload, read
from linear_upscale import indices, pixels
from noise import decode
from protocol import Experiment, get_vae, scales, write_json
from response_controls import BASE, ROOT, SCRATCH, START, TRIALS, digest, weights
from steppe_codes import checkpoint, codes
from steppe_response import SEED, directions, masks, metrics, responses

EXPERIMENT = Experiment(BASE, False)
SOURCE = SCRATCH / "response"
OUTPUT = ROOT / "edits"
BATCH = 4
MODES = ("clean", "white", "swapped", "steppe", "full", "white_full", "short", "white_short")
DISPLAY = (0, 8, 31, 76, 103)
NAMES = (BASE, START, *TRIALS)


def data_path(i: int) -> Path:
    return SOURCE / f"edits_{i:03}.pt"


def teaching_path(i: int) -> Path:
    return SOURCE / f"teacher_{i:03}.pt"


def save(path: Path, items: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(items, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def prepare() -> None:
    """Prepare deterministic held-out edits in the original encoder coordinates with disjoint noise seeds."""
    start = time.monotonic()
    cv2.setNumThreads(1)
    rows = indices(1000)
    _, settings = checkpoint(EXPERIMENT)
    high, low = EXPERIMENT.maps(True)
    _, spread, _ = scales(EXPERIMENT.statistics(), "cpu")
    target = torch.from_numpy(high[rows])
    predicted = codes(EXPERIMENT)[rows]
    condition = torch.from_numpy(low[rows])
    error = predicted - target
    normalized = error / spread
    white = torch.randn(error.shape, generator=torch.Generator().manual_seed(SEED + 971))
    white *= (
        error.square().mean((2, 3), keepdim=True).sqrt()
        / white.square().mean((2, 3), keepdim=True).sqrt()
    )
    torch.testing.assert_close(
        error.square().mean((2, 3)), white.square().mean((2, 3)), atol=5e-6, rtol=3e-6
    )
    trials = directions(normalized, SEED)
    rgb = pixels(True, 1024)
    changed = {k: target + v * spread for k, v in trials.items()}
    changed["full"] = predicted
    changed["white_full"] = target + white
    assert len(rows) == len(predicted) == 128
    for i in range(0, len(rows), BATCH):
        part = slice(i, i + BATCH)
        record = dict(
            rows=rows[part].tolist(),
            clean=target[part].clone(),
            low=condition[part].clone(),
            regions=masks(rgb[part]),
            rgb=rgb[part].clone(),
            **{k: v[part].clone() for k, v in changed.items()},
        )
        assert record["regions"].shape == (BATCH, 2, 1024, 1024)
        save(data_path(i), record)
    info = dict(
        settings=settings,
        rows=rows.tolist(),
        original=payload(target),
        predicted=payload(predicted),
        condition=payload(condition),
        rgb=payload(rgb),
        seed=SEED,
        seconds=time.monotonic() - start,
        paths=[digest(data_path(i)) for i in range(0, len(rows), BATCH)],
    )
    write_json(OUTPUT / "data.json", info)
    print("prepared", len(rows), info["predicted"], round(info["seconds"], 1), flush=True)


def parts(i: int, info: dict) -> dict:
    assert digest(data_path(i)) == info["paths"][i // BATCH]
    return torch.load(data_path(i), map_location="cpu", weights_only=True, mmap=True)


@torch.no_grad()
def teacher(smoke: bool) -> None:
    from cache_ar09_responses import SIGMAS, STEPS, Generator

    start = time.monotonic()
    engine = Generator()
    info = read(OUTPUT / "data.json")
    assert checkpoint(EXPERIMENT)[1] == info["settings"]
    previous = read(EXPERIMENT.output / "benchmark" / "per_image.json")
    files = []
    for i in range(0, 4 if smoke else 128, BATCH):
        batch = parts(i, info)
        matched, denoised = engine.changed(batch["clean"].cuda(), batch["low"].cuda(), i + 100000)
        batch.update(short=denoised, white_short=matched)
        images = {k: decode(engine.teacher, batch[k].cuda()).float().cpu() for k in MODES}
        if i == 0:
            check = decode(engine.teacher, batch["clean"].cuda())
            torch.testing.assert_close(images["clean"], check.cpu(), rtol=0, atol=0)
        truth = batch["rgb"].cuda().float() / 255
        output = images["full"].cuda().mul(255).round().div(255)
        psnr = -10 * (output.double() - truth.double()).square().mean((1, 2, 3)).log10()
        expected = np.asarray(previous["psnr"])[batch["rows"]]
        np.testing.assert_allclose(psnr.cpu(), expected, atol=1e-5, rtol=0)
        if smoke:
            print("teacher", batch["rows"], psnr.tolist(), flush=True)
            return
        save(teaching_path(i), dict(images=images, short=denoised.cpu(), white_short=matched.cpu()))
        files.append(digest(teaching_path(i)))
    result = dict(
        sha256=files,
        source=digest(OUTPUT / "data.json"),
        weights=digest(weights(BASE)),
        sigmas=SIGMAS,
        steps=STEPS,
        seconds=time.monotonic() - start,
    )
    write_json(OUTPUT / "teacher.json", result)
    print("teacher", len(files), round(result["seconds"], 1), flush=True)


def errors(
    actual: torch.Tensor, clean: torch.Tensor, taught: torch.Tensor, original: torch.Tensor
) -> torch.Tensor:
    """Compare FP32 RGB [B,3,1024,1024] pairs in [0,1] and return [B,11] energies in squared byte levels."""
    u = (taught - original) * 255
    v = (actual - clean) * 255
    difference = v - u
    initial = (clean - original) * 255
    final = (actual - taught) * 255
    low = functional.avg_pool2d(difference, 8)
    components = [x.square().mean((1, 2, 3)) for x in (u, v, difference, initial, final, low)]
    components.extend([x.mean((1, 2, 3)) for x in (u * v, difference * initial)])
    uh = u - functional.interpolate(functional.avg_pool2d(u, 8), scale_factor=8, mode="nearest")
    vh = v - functional.interpolate(functional.avg_pool2d(v, 8), scale_factor=8, mode="nearest")
    components.extend([x.mean((1, 2, 3)) for x in (uh.square(), vh.square(), uh * vh)])
    return torch.stack(components, 1)


def summary(measurements: np.ndarray) -> dict:
    u, v, d, initial, final, low, uv, cross, uh, vh, high_cross = measurements.mean(axis=0).tolist()
    np.testing.assert_allclose(d + initial + 2 * cross, final, atol=5e-5, rtol=1e-5)
    np.testing.assert_allclose(u + v - 2 * uv, d, atol=5e-5, rtol=1e-5)
    return dict(
        teacher_rms=u**0.5,
        rms=v**0.5,
        delta=d**0.5,
        base_error=initial**0.5,
        changed_error=final**0.5,
        pooled_error=low**0.5,
        relative=(d / u) ** 0.5,
        projection=uv / u,
        cosine=uv / (u * v) ** 0.5,
        cross=2 * cross,
        residual_gain=high_cross / uh,
        residual_cosine=high_cross / (uh * vh) ** 0.5,
    )


@torch.no_grad()
def compare(name: str, smoke: bool) -> None:
    start = time.monotonic()
    evidence = read(OUTPUT / "teacher.json")
    assert evidence["weights"] == digest(weights(BASE)) and evidence["source"] == digest(
        OUTPUT / "data.json"
    )
    info = read(OUTPUT / "data.json")
    model = get_vae(name).eval().requires_grad_(False) if name != BASE else None
    _, spread, _ = scales(EXPERIMENT.statistics(), "cpu")
    records = {k: dict(response=[], errors=[], normalized=[], psnr=[]) for k in MODES[1:]}
    for i in range(0, 4 if smoke else 128, BATCH):
        batch = parts(i, info)
        if name == BASE:
            assert digest(teaching_path(i)) == evidence["sha256"][i // BATCH]
        targets = torch.load(teaching_path(i), map_location="cpu", weights_only=True, mmap=True)
        reference = targets.pop("images")
        batch.update(targets)
        region = batch["regions"].cuda()
        truth = batch["rgb"].cuda().float() / 255
        original = reference["clean"].cuda()
        clean = decode(model, batch["clean"].cuda()) if model is not None else original
        selected = {}
        for k in MODES[1:]:
            taught = reference[k].cuda()
            actual = decode(model, batch[k].cuda()) if model is not None else taught
            normalized = ((batch[k] - batch["clean"]) / spread).square().mean((1, 2, 3)).sqrt()
            quantized = actual.mul(255).round().div(255)
            psnr = -10 * (quantized.double() - truth.double()).square().mean((1, 2, 3)).log10()
            records[k]["response"].extend(responses(clean, actual, region).tolist())
            records[k]["errors"].extend(errors(actual, clean, taught, original).tolist())
            records[k]["normalized"].extend(normalized.tolist())
            records[k]["psnr"].extend(psnr.tolist())
            if k in ("white", "full", "short", "white_full"):
                selected[k] = actual
        for off in range(BATCH):
            if i + off in DISPLAY and not smoke:
                images = {"original": truth, "clean": clean, **selected}
                save(
                    OUTPUT / "examples" / f"{name}_{i + off:03}.pt",
                    {k: x[off].cpu().contiguous().clone() for k, x in images.items()},
                )
    result = {}
    for mode, values in records.items():
        stats = metrics(np.asarray(values["response"]))[0]
        extra = summary(np.asarray(values["errors"]))
        result[mode] = dict(
            zip(
                ("db", "flat", "edge", "edge_fraction", "boundary", "midpoint"),
                stats.tolist(),
                strict=True,
            ),
            **extra,
            normalized=float(np.mean(values["normalized"])),
            psnr=float(np.mean(values["psnr"])),
        )
        print(
            name,
            mode,
            *(
                round(result[mode][k], 4)
                for k in (
                    "normalized",
                    "rms",
                    "relative",
                    "projection",
                    "cosine",
                    "changed_error",
                    "flat",
                    "edge_fraction",
                    "boundary",
                )
            ),
            flush=True,
        )
    if smoke:
        return
    if name == BASE:
        previous = read(ROOT.parent / "steppe_response" / f"{BASE}.json")
        for key in ("white", "swapped", "steppe", "full"):
            np.testing.assert_allclose(
                records[key]["response"], previous["modes"][key], rtol=3e-5, atol=1e-6
            )
    for k, j in (("white_full", "full"), ("white_short", "short")):
        np.testing.assert_allclose(
            records[k]["normalized"], records[j]["normalized"], rtol=4e-4, atol=1e-5
        )
    write_json(
        OUTPUT / f"{name}.json",
        dict(
            name=name,
            weights=digest(weights(name)),
            source=evidence["source"],
            rows=info["rows"],
            results=result,
            values=records,
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("prepare", "teacher", *NAMES))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.name == "prepare":
        prepare()
    elif args.name == "teacher":
        teacher(args.smoke)
    else:
        compare(args.name, args.smoke)
