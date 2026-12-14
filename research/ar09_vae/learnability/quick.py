"""Reproduce the 15,136-update DiT checkpoint for one frozen AR09 VAE."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    BATCH,
    IMAGES,
    RESULTS,
    SCRATCH,
    SEED,
    STEPS,
    TRAIN,
    cache_file,
    get_vae,
    write_json,
)
from continuation import TRIALS
from metrics import Evaluator, prepare_reference
from prepare import prepare, weights_digest
from train import EMA, GROUP, Training, evaluate

UPDATES = 15136
QUICK = RESULTS / "quick"
SHEETS = IMAGES / "dit-5min"


def reference() -> dict | None:
    """Return the paired reference record when the original full learning curve is available."""
    path = RESULTS / "flux2" / "metrics.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    assert record["points"][0]["steps"] == UPDATES
    assert (record["batch"], record["seed"], record["euler_steps"]) == (BATCH, SEED, STEPS)
    return record


def train(data: dict, smoke: bool) -> tuple[Training, str]:
    trainer = Training(data)
    initial = trainer.weight_hash()
    baseline = reference()
    if baseline:
        assert baseline["initial_sha256"] == initial
    updates = 256 if smoke else UPDATES
    assert updates % GROUP == 0
    torch.cuda.synchronize()
    start = time.monotonic()
    for _ in range(updates // GROUP):
        trainer.advance(decay=1.0, warmup_steps=1000)
        if trainer.steps % 1024 == 0 or trainer.steps == updates:
            loss, norm = trainer.metrics[:2].tolist()
            if not math.isfinite(loss + norm):
                raise FloatingPointError((trainer.steps, loss, norm))
            print(
                trainer.steps,
                "updates",
                round(time.monotonic() - start, 2),
                "s",
                loss,
                norm,
                flush=True,
            )
    trainer.seconds = time.monotonic() - start
    if baseline and not smoke:
        assert baseline["points"][0]["draw"] == trainer.fingerprint()
    return trainer, initial


def run(name: str, smoke: bool) -> None:
    """Evaluate one model without changing its training timer or reconstruction leaderboard."""
    assert name in ("flux2", "kvae", "initial4", "initial8", "initial16", "initial32", *TRIALS) or (
        len(name) == 4 and name.isdigit()
    )
    root = SCRATCH / "quick_smoke" if smoke else QUICK
    images = root / "images" if smoke else SHEETS
    output = root / name
    output.mkdir(exist_ok=True, parents=True)
    dataset = hashlib.sha256((TRAIN / "manifest.json").read_bytes()).hexdigest()
    weights = weights_digest(name)
    path = output / "metrics.json"
    if path.exists() and not smoke:
        previous = json.loads(path.read_text())
        if (
            previous["weights_sha256"] == weights
            and previous["dataset_sha256"] == dataset
            and previous["steps"] == UPDATES
            and (images / name / "05min.png").exists()
        ):
            print("Reusing completed check", name, previous["fid"])
            return
    prepare_reference()
    model = get_vae(name).eval().requires_grad_(False)
    prepare(name, model)
    torch.cuda.empty_cache()
    data = torch.load(cache_file(name), weights_only=True, map_location="cuda")
    assert (
        data["vae"] == name
        and data["weights_sha256"] == weights
        and data["dataset_sha256"] == dataset
    )
    evaluator = Evaluator()
    trainer, initial = train(data, smoke)
    if not smoke:
        torch.save(trainer.ema.state_dict(), output / "05min.pt")
    result = evaluate(
        data, model, evaluator, output, images, 5, smoke, trainer.ema.ema_model, check_edges=True
    )
    result.update(
        vae=name,
        smoke=smoke,
        steps=trainer.steps,
        samples_seen=trainer.steps * BATCH,
        training_seconds=trainer.seconds,
        draw=trainer.fingerprint(),
        initial_sha256=initial,
        dataset_sha256=dataset,
        weights_sha256=weights,
        batch=BATCH,
        seed=SEED,
        ema=EMA,
        euler_steps=STEPS,
        hff=None,
        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
    )
    write_json(path, result)
    print(
        "DiT check",
        name,
        {
            key: round(result[key], 5)
            for key in ("fid", "kid", "class_accuracy", "training_seconds")
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.name, args.smoke)


if __name__ == "__main__":
    main()
