"""Distributed production VAE training with wall-clock benchmarks, controls and R2 resume."""

import argparse
import json
import time
from dataclasses import asdict

import torch
import torch.distributed as distributed
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import BENCHMARK_OUTPUTS_DIRECTORY
from stdev.pipelines.vae.checkpoint import Progress, Uploads, read, restore, save
from stdev.pipelines.vae.engine import Engine, clock, initialize, rank, world
from stdev.pipelines.vae.evaluation import axis, inference_copy
from stdev.pipelines.vae.stages import add_arguments, build
from stdev.training.run_paths import RunPaths, training_run_paths


def controls(paths: RunPaths, progress: Progress) -> bool:
    signals = torch.zeros(2, dtype=torch.float64, device="cuda")
    if rank() == 0:
        if paths.decay_request.exists() and progress.decay_start is None:
            hours = float(paths.decay_request.read_text().strip() or "1")
            if hours <= 0:
                raise ValueError("Decay hours must be positive")
            signals[0] = hours * 3600
            paths.decay_request.unlink()
        if paths.stop_request.exists():
            signals[1] = 1
    if world() > 1:
        distributed.broadcast(signals, 0)
    decay, stop = signals.tolist()
    if decay > 0:
        progress.decay_start, progress.decay_duration = progress.elapsed, decay
    return bool(stop)


def log_references(writer: SummaryWriter, alpha: bool) -> None:
    base = BENCHMARK_OUTPUTS_DIRECTORY / "vae_roundtrip_axis_v1_1k"
    for label in ("flux2", "kvae_image_3_0", "0133"):
        path = base / f"production_v1_{label}" / "metrics.json"
        if path.exists():
            metrics = json.loads(path.read_text())
            assert metrics["settings"]["num_samples"] == 1000
            for key, value in metrics["quality"].items():
                writer.add_scalar(f"reference/{label}/{key}", value, 0)
    if alpha:
        for label in ("0042", "oracle", "ming"):
            path = (
                BENCHMARK_OUTPUTS_DIRECTORY
                / "ar10_rgba"
                / f"production_v1_{label}"
                / "metrics.json"
            )
            if path.exists():
                metrics = json.loads(path.read_text())
                assert metrics["settings"]["num_samples"] == 8192
                for key, value in metrics["quality"].items():
                    writer.add_scalar(f"reference/{label}/{key}", value, 0)
    writer.flush()


def evaluate(
    engine: Engine, paths: RunPaths, progress: Progress, writer: SummaryWriter | None, use_ema: bool
) -> dict[str, float]:
    label = "ema" if use_ema else "raw"
    target = paths.root / "evaluations" / f"step_{progress.step:09d}_{label}"
    network = inference_copy(
        engine.stage.model, engine.ema.ema_model if engine.ema else None, use_ema
    )
    if engine.stage.config["stage"] == "rgb":
        scores = axis(network, target, label, progress.step)
    else:
        from stdev.pipelines.vae.layer_evaluation import evaluate_paired

        scores = evaluate_paired(network, engine.stage.config, target, label, progress.step)
    key = engine.stage.score_key
    if world() > 1:
        primary = torch.tensor(scores[key], dtype=torch.float64, device="cuda")
        distributed.broadcast(primary, 0)
        scores[key] = primary.item()
    if writer:
        for name, value in scores.items():
            writer.add_scalar(f"benchmark/{label}/{name}", value, progress.step)
        writer.add_scalar(f"benchmark/{label}/elapsed", progress.elapsed, progress.step)
        writer.flush()
    return scores


def fit(args: argparse.Namespace, paths: RunPaths, engine: Engine, progress: Progress) -> None:
    progress.training_budget = engine.stage.config.get("training_budget")
    writer = (
        SummaryWriter(
            str(paths.tensorboard),
            flush_secs=30,
            purge_step=progress.step + 1 if progress.step else None,
        )
        if rank() == 0
        else None
    )
    if writer:
        log_references(writer, engine.stage.config["stage"] != "rgb")
        print("start", asdict(progress), engine.stage.config, flush=True)
    uploads = Uploads(paths)
    if not args.no_upload:
        uploads.recover(progress)
    start = time.monotonic() - progress.elapsed
    window = time.monotonic()
    report = progress.elapsed
    active = progress.trained
    stopping = False
    while not stopping:
        group = min(8, args.max_steps - progress.step) if args.max_steps else 8
        if group <= 0:
            break
        warmup = min(1.0, (progress.step + group) / engine.stage.warmup)
        learning_rate = engine.stage.rate * warmup * progress.factor(active)
        engine.rate.fill_(learning_rate)
        for _ in range(group):
            engine.step()
        torch.cuda.synchronize()
        progress.step += group
        progress.elapsed = clock(time.monotonic() - start)
        if progress.training_budget is not None:
            active = progress.trained + clock(time.monotonic() - window)
        limited = bool(args.max_steps and progress.step >= args.max_steps)
        scheduled = progress.elapsed >= progress.next_evaluation
        hourly = progress.elapsed >= progress.next_upload
        if progress.elapsed < report and not (
            limited or scheduled or hourly or progress.done(active)
        ):
            continue
        training_seconds = clock(time.monotonic() - window)
        stats = engine.statistics(training_seconds)
        progress.trained += training_seconds
        active = progress.trained
        for name in engine.stage.sources:
            progress.samples[name] = progress.samples.get(name, 0) + stats[f"data/{name}"]
        stopping = controls(paths, progress) or limited
        progress.finished = progress.done()
        if writer:
            uploads.verify()
            stats.update(lr=learning_rate, elapsed=progress.elapsed, trained=progress.trained)
            print("train", progress.step, {k: round(v, 7) for k, v in stats.items()}, flush=True)
            for name, value in stats.items():
                writer.add_scalar(f"train/{name}", value, progress.step)
            writer.flush()
        report = progress.elapsed + 30
        if hourly:
            progress.next_upload += 3600
        benchmark = scheduled or progress.finished or (limited and args.evaluate)
        improved = False
        if benchmark:
            timestamp = progress.next_evaluation if scheduled else progress.elapsed
            if scheduled:
                progress.next_evaluation += 600
            scores = evaluate(engine, paths, progress, writer, False)
            progress.elapsed = clock(time.monotonic() - start)
            previous = progress.decay_start
            improved = progress.observe(scores[engine.stage.score_key], timestamp)
            if rank() == 0:
                print(
                    "best",
                    progress.best,
                    "step",
                    progress.best_step,
                    "at",
                    progress.best_time,
                    flush=True,
                )
                if previous is None and progress.decay_start is not None:
                    print("Plateau reached, starting decay at", progress.decay_start, flush=True)
            if progress.finished:
                evaluate(engine, paths, progress, writer, True)
        stopping = stopping or progress.finished
        if benchmark or stopping or hourly:
            transfer = (stopping or hourly) and not args.no_upload
            if transfer:
                progress.upload_step = progress.step
            path = save(paths, progress, engine, improved)
            if transfer:
                uploads.upload(path)
        window = time.monotonic()
    if writer:
        writer.close()
        uploads.verify(block=True)
        if progress.finished:
            paths.training_done.write_text(json.dumps(asdict(progress), indent=2))
        print("complete" if progress.finished else "stopped", asdict(progress), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    add_arguments(parser)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.tiny and not (args.max_steps and args.no_upload):
        parser.error("Use --tiny with --max-steps and --no-upload")
    initialize()
    paths = training_run_paths(args.run_name)
    paths.create()
    progress, payload = read(paths)
    if progress.finished and not paths.training_done.exists() and rank() == 0:
        if not args.no_upload:
            uploads = Uploads(paths)
            uploads.recover(progress)
            uploads.verify(block=True)
        paths.training_done.write_text(json.dumps(asdict(progress), indent=2))
        print("complete", asdict(progress), flush=True)
    elif not progress.finished and not paths.training_done.exists():
        with torch.cuda.stream(torch.cuda.Stream()):
            stage = build(args, progress.step)
            if rank() == 0:
                print(
                    "training ranks",
                    world(),
                    "parameters",
                    sum(p.numel() for p in stage.model.parameters()),
                    flush=True,
                )
            engine = Engine(stage)
            if payload:
                restore(engine, payload)
                del payload
                if rank() == 0:
                    print("restored step", progress.step, flush=True)
            try:
                fit(args, paths, engine, progress)
            finally:
                engine.close()
    if world() > 1:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
