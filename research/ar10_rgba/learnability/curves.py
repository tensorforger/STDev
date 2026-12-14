"""Confirm short DiT results with an uninterrupted 30-minute trajectory and fixed sample noise."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from stdev.paths import BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from flow import BATCH, EMA, LEARNING_RATE, UPDATES, Probe, trunk_digest

sys.path.insert(0, str(Path(__file__).parent))
from probe import (
    DATASET,
    DEV,
    ROOT,
    decode,
    evaluate,
    evaluate_layers,
    evaluation_reference,
    extract,
    network,
    prepare,
    vae_for,
    write_json,
)

SECONDS = 1800


def fit(learner: Probe, directory: Path, smoke: bool) -> dict:
    """Save five-minute EMA points with the same updates, loss, optimizer and capture as the short trial."""
    matched = 128 if smoke else UPDATES
    steps = {"matched": matched, "matched_late": matched * 5}
    times = {f"minutes_{i:02}": i * (0.5 if smoke else 60) for i in range(5, 30, 5)}
    times["timed"] = 15 if smoke else SECONDS
    result = dict(
        initial=learner.weight_hash(),
        trunk=trunk_digest(learner.model),
        parameters=sum(p.numel() for p in learner.model.parameters()),
        batch=BATCH,
        ema=EMA,
        rate=LEARNING_RATE,
        points={},
    )
    snapshots = result["points"]
    torch.cuda.synchronize()
    start = time.monotonic()
    elapsed = 0.0
    while elapsed < times["timed"] or learner.steps < steps["matched_late"]:
        learner.advance(decay=1.0, warmup_steps=1000)
        elapsed = time.monotonic() - start
        keys = [key for key, goal in steps.items() if learner.steps == goal]
        keys.extend(key for key, goal in times.items() if elapsed >= goal and key not in snapshots)
        if keys or learner.steps % 1024 == 0:
            loss, norm = learner.metrics[:2].tolist()
            if not math.isfinite(loss + norm):
                raise FloatingPointError((learner.steps, loss, norm))
            print(
                learner.steps, round(elapsed, 2), round(loss, 5), round(norm, 5), keys, flush=True
            )
        if keys:
            pause = time.monotonic()
            path = directory / (keys[0] + ".pt")
            torch.save(learner.ema.state_dict(), path)
            for key in keys:
                snapshots[key] = dict(
                    steps=learner.steps,
                    seconds=elapsed,
                    draw=learner.fingerprint(),
                    ema_file=path.name,
                    loss=loss,
                )
            write_json(directory / "training.json", result)
            torch.cuda.synchronize()
            start += time.monotonic() - pause
    assert set(snapshots) == set(steps) | set(times)
    return result


def compare(short: dict, long: dict) -> None:
    """Require the original held-out set, VAE, initialization and matched random draw."""
    for key in ("seed", "weights", "vae", "task", "hff", "dtype", "posterior"):
        assert long[key] == short[key], key
    for key in ("channels", "train_sha256", "test_sha256", "train", "test"):
        assert long["data"][key] == short["data"][key], key
    for key in ("initial", "trunk", "parameters", "ema", "rate", "batch"):
        assert long["training"][key] == short["training"][key], key
    for key in ("steps", "draw"):
        assert (
            long["training"]["points"]["matched"][key]
            == short["training"]["points"]["matched"][key]
        ), key


def run(name: str, task: str, seed: int, smoke: bool) -> None:
    model, weights = vae_for(name)
    model.requires_grad_(False).eval()
    suffix = f"{name}-{SECONDS}s-{UPDATES}u"
    root = (DEV / "smoke_curves") if smoke else ROOT
    directory = root / task / str(seed) / suffix
    directory.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        vae=name,
        task=task,
        seed=seed,
        weights=weights,
        smoke=smoke,
        hff=None,
        posterior="mean",
        dtype="bf16",
    )
    final = directory / "metrics.json"
    if final.exists() and not smoke:
        record = json.loads(final.read_text())
        assert (
            all(record[k] == v for k, v in metadata.items()) and "matched_late" in record["results"]
        )
        return
    shortfile = ROOT / task / str(seed) / name / "metrics.json"
    if not smoke:
        assert shortfile.is_file()
    plots = directory / "plots" if smoke else DEV / "images" / "generation" / task / str(seed)
    plots.mkdir(exist_ok=True, parents=True)
    data, meta = prepare(model, task, smoke, False)
    real = (
        evaluation_reference(BENCHMARK_DATA_DIRECTORY / DATASET)
        if task == "layers" and not smoke
        else None
    )
    validation = data.pop("raw_validation")
    result = dict(**metadata, data=meta)
    if real is not None:
        pixels = decode(model, validation, None)
        result["reconstruction"] = evaluate_layers(
            real, extract(pixels, data["classes"], network("cuda"))
        )
        del pixels
    del validation
    torch.cuda.empty_cache()
    token = data.pop("training")
    classes = data.pop("labels")
    ready = directory / "snapshots.json"
    if ready.exists() and not smoke:
        saved = json.loads(ready.read_text())
        assert saved["settings"] == metadata
        result["training"] = saved["training"]
    else:
        learner = Probe(token, classes, seed)
        result["training"] = fit(learner, directory, smoke)
        del learner
        write_json(ready, dict(settings=metadata, training=result["training"]))
    del token, classes
    torch.cuda.empty_cache()
    if not smoke:
        compare(json.loads(shortfile.read_text()), result)
    result["results"] = {}
    evaluated = {}
    for key, point in result["training"]["points"].items():
        checkpoint = directory / point["ema_file"]
        metrics = directory / (point["ema_file"] + ".json")
        if checkpoint not in evaluated:
            if metrics.exists() and not smoke:
                measured = json.loads(metrics.read_text())
                assert measured["settings"] == metadata and measured["point"] == point
                evaluated[checkpoint] = measured["result"]
            else:
                value = evaluate(
                    data,
                    meta,
                    model,
                    task,
                    directory,
                    plots,
                    suffix,
                    key,
                    checkpoint,
                    seed,
                    smoke,
                    real,
                )
                write_json(metrics, dict(settings=metadata, point=point, result=value))
                evaluated[checkpoint] = value
        result["results"][key] = evaluated[checkpoint]
    result["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    write_json(final, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("task", choices=["layers", "photo"])
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.name, args.task, args.seed, args.smoke)


if __name__ == "__main__":
    main()
