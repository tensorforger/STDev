"""Run two matched 30-minute AR10 layer probes on the original and new 48-channel pairs."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.vae.alpha import load_pair
from stdev.pipelines.vae.paired import PairedClock
from stdev.pipelines.vae.selection import selection, write_json
from stdev.training.run_paths import training_run_paths

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba" / "learnability"))
import probe as protocol
from flow import BATCH, EMA, LEARNING_RATE, UPDATES, Probe, trunk_digest

REFERENCE = "79a458719a5318927995bbe488b03a773d3983779d57a09a71dc36a25fd0e41a"
MANIFESTS = (
    "3effe5b476a0eec2532db46221ad002ee29dc8f4c0a25c93cf221ee89252b9c7",
    "a711bf9f93a98b670bc4fdedc03a1289794a21a9437a404fd2f61ce223ff1db5",
)


def fit(learner: Probe, clock: PairedClock, folder: Path, smoke: bool) -> dict:
    """Hold the AR10 rate constant after warmup and align draws at both test points."""
    matched = 64 if smoke else UPDATES
    short_duration = 3 if smoke else 300
    duration = 6 if smoke else 1800
    record = dict(
        initial=learner.weight_hash(),
        trunk=trunk_digest(learner.model),
        parameters=sum(parameter.numel() for parameter in learner.model.parameters()),
        batch=BATCH,
        ema=EMA,
        rate=LEARNING_RATE,
        points={},
    )
    clock.exchange("initial", check=record["initial"])
    started = time.monotonic()
    elapsed = 0.0
    report = 0.0
    while elapsed < duration or learner.steps < matched:
        learner.advance(decay=1.0, warmup_steps=1000)
        elapsed = clock.exchange(f"step/{learner.steps}", started)
        keys = []
        if learner.steps == matched:
            keys.append("matched")
        if elapsed >= short_duration and "short" not in record["points"]:
            keys.append("short")
        if elapsed >= duration and "timed" not in record["points"]:
            keys.append("timed")
        if elapsed >= report or keys:
            loss, norm = learner.metrics[:2].tolist()
            if not math.isfinite(loss + norm):
                raise FloatingPointError((learner.steps, loss, norm))
            print(
                "Train",
                clock.rank,
                round(elapsed, 2),
                learner.steps,
                round(loss, 5),
                round(norm, 5),
                flush=True,
            )
            report = elapsed + 30
        for key in keys:
            pause = time.monotonic()
            draw = learner.fingerprint()
            torch.save(learner.ema.state_dict(), folder / f"{key}.pt")
            record["points"][key] = dict(steps=learner.steps, seconds=elapsed, draw=draw, loss=loss)
            write_json(folder / "training.json", record)
            clock.exchange(f"saved/{key}", check=draw)
            started += time.monotonic() - pause
    return record


def compare(clock: PairedClock, root: Path) -> None:
    differences = []
    for seed in range(910, 910 + clock.count // 2):
        baseline, candidate = [
            json.loads((root / f"{name}_{seed}" / "metrics.json").read_text())
            for name in ("0042", "production")
        ]
        for key in ("initial", "batch", "trunk", "parameters", "ema", "rate"):
            if baseline["training"][key] != candidate["training"][key]:
                raise ValueError(f"Different {key} for paired layer probes")
        for stage in ("matched", "short", "timed"):
            first, second = [
                record["training"]["points"][stage] for record in (baseline, candidate)
            ]
            for key in ("draw", "steps", "seconds"):
                if first[key] != second[key]:
                    raise ValueError(f"Different {key} at {stage}")
            reference = baseline["results"][stage]
            trial = candidate["results"][stage]
            differences.append(
                dict(
                    seed=seed,
                    stage=stage,
                    steps=first["steps"],
                    reference_fid=reference["fid"],
                    production_fid=trial["fid"],
                    reference_alpha_fid=reference["alpha_fid"],
                    production_alpha_fid=trial["alpha_fid"],
                    **{
                        f"delta_{name}": trial[name] - reference[name]
                        for name in ("fid", "kid", "alpha_fid", "alpha_kid")
                    },
                )
            )
    write_json(root / "paired.json", dict(comparisons=differences))
    print("Paired", differences, flush=True)


def run(rgb_run: str, alpha_run: str, run_name: str, smoke: bool) -> None:
    clock = PairedClock()
    paths = training_run_paths(run_name)
    paths.create()
    seed = 910 + clock.rank // 2
    if clock.rank % 2:
        label = "production"
        model = load_pair(rgb_run, alpha_run).to(
            device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
        )
        weights = [selection(run)["sha256"] for run in (rgb_run, alpha_run)]
    else:
        label = "0042"
        model, checksum = protocol.vae_for(label)
        if checksum != REFERENCE:
            raise ValueError("Wrong 0042 pair")
        weights = [checksum]
    model.requires_grad_(False).eval()
    identifier = f"{label}_{seed}"
    output = paths.benchmarks / identifier
    output.mkdir(exist_ok=True, parents=True)
    writer = SummaryWriter(str(paths.tensorboard / identifier))
    data, metadata = protocol.prepare(model, "layers", smoke, False)
    if (metadata["train_sha256"], metadata["test_sha256"]) != MANIFESTS:
        raise ValueError("Unexpected generation split")
    if metadata["channels"] != 48 or metadata["constant"]:
        raise ValueError("The 48-channel generation task requires all coordinates")
    folder = BENCHMARK_DATA_DIRECTORY / protocol.DATASET
    if clock.rank == 0 and not smoke:
        protocol.evaluation_reference(folder)
    clock.exchange("reference")
    real = protocol.evaluation_reference(folder) if not smoke else None
    validation = data.pop("raw_validation")
    record = dict(
        name=identifier,
        weights=weights,
        seed=seed,
        smoke=smoke,
        hff=None,
        guidance=None,
        dtype="bf16",
        posterior="mean",
        data=metadata,
        results={},
    )
    if real is not None:
        pixels = protocol.decode(model, validation, None)
        record["reconstruction"] = protocol.evaluate_layers(
            real, protocol.extract(pixels, data["classes"], protocol.network("cuda"))
        )
        del pixels
    del validation
    learner = Probe(data.pop("training"), data.pop("labels"), seed)
    record["training"] = fit(learner, clock, output, smoke)
    learner.graph.reset()
    del learner
    torch.cuda.empty_cache()
    original = protocol.ROOT / "layers" / "910" / "0042" / "metrics.json"
    if not smoke and seed == 910 and original.exists():
        archive = json.loads(original.read_text())["training"]
        record["archive_draw_match"] = (
            record["training"]["initial"] == archive["initial"]
            and record["training"]["points"]["matched"]["draw"]
            == archive["points"]["matched"]["draw"]
        )
    for key in ("matched", "short", "timed"):
        target = output / key
        target.mkdir(exist_ok=True)
        measured = protocol.evaluate(
            data,
            metadata,
            model,
            "layers",
            target,
            target,
            identifier,
            "matched",
            output / f"{key}.pt",
            seed,
            smoke,
            real,
        )
        record["results"][key] = measured
        for metric in ("fid", "kid", "alpha_fid", "alpha_kid"):
            writer.add_scalar(
                f"layers/{metric}", measured[metric], record["training"]["points"][key]["steps"]
            )
        writer.flush()
        write_json(output / "metrics.json", record)
        print("Evaluation", identifier, key, measured["fid"], measured["alpha_fid"], flush=True)
    writer.close()
    clock.exchange("evaluated")
    if clock.rank == 0:
        compare(clock, paths.benchmarks)
        if not smoke:
            paths.training_done.write_text(run_name + "\n")
    clock.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-run", required=True)
    parser.add_argument("--alpha-run", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.rgb_run, args.alpha_run, args.run_name, args.smoke)


if __name__ == "__main__":
    main()
