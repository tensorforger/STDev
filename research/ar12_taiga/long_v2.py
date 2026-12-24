"""Train mixed resolutions with optional DINOv2 moments and per-image phase loss."""

import json
import math
import time
from dataclasses import asdict

import torch
from bounded_v1 import BoundedMixture
from distribution_v1 import MEASUREMENTS, DistributionUpdate
from image_phase_v1 import PerImage
from interface import Plan
from long_v1 import breakdown, publish
from ranking_v1 import RankingUpdate
from reconstruction_v1 import save, signature
from token_v1 import TokenUpdate
from torch.utils.tensorboard import SummaryWriter
from warmup_v1 import prewarm_all

from stdev.paths import MODELS_DIRECTORY
from stdev.training.run_paths import training_run_paths


def operation(plan: Plan) -> type[DistributionUpdate]:
    """Select the identical training loss for continuations and short controls."""
    settings = plan.options
    if settings.get("token_ratio"):
        if settings.get("ranking") or not settings.get("distribution"):
            if "ranking" not in settings:
                raise ValueError("Specify the ranking fraction, including zero for plain hinge")
            return RankingUpdate
        return TokenUpdate
    if settings.get("ranking"):
        raise ValueError("Use a positive token critic ratio with ranking")
    return DistributionUpdate


def train(plan: Plan, smoke: bool) -> None:
    """Save raw and EMA snapshots after a complete set of optimizer updates."""
    torch.manual_seed(plan.seed)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    folder = plan.output(smoke)
    print(json.dumps(asdict(plan)), flush=True)
    data = BoundedMixture(plan)
    runner = operation(plan)(plan)
    if plan.options.get("image_phase"):
        if not runner.objective.penalty:
            raise ValueError("Choose a positive phase weight")
        runner.objective = PerImage(runner.objective)
    graphs = prewarm_all(runner, data)
    writer = None if smoke else SummaryWriter(str(folder / "tensorboard"))
    parameters = sum(p.numel() for p in runner.model.parameters())
    print("parameters", parameters, "initial", runner.initial, flush=True)
    controls = training_run_paths("ar12_taiga_" + plan.name)
    if not smoke:
        controls.control.mkdir(exist_ok=True, parents=True)
    interval = plan.options.get("save_interval", 3600)
    if interval < 60 or interval % 60:
        raise ValueError("Use a positive whole number of minutes between saves")
    next_save = interval
    snapshots = []
    steps = pixels = count = updates = 0
    stats = torch.zeros(len(MEASUREMENTS), device="cuda")
    smoke_steps = plan.options.get("smoke_steps", 48)
    elapsed = next_report = 0.0
    stopped = False

    def summary() -> dict:
        current = breakdown(data)
        if (
            sum(current["samples_per_source"].values()) != count
            or sum(current["updates_per_geometry"].values()) != steps
        ):
            raise RuntimeError((count, steps, current))
        return dict(
            seconds=elapsed,
            steps=steps,
            samples=count,
            pixels=pixels,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            parameters=parameters,
            initial=runner.initial,
            last=scores,
            snapshots=snapshots,
            **current,
        )

    torch.cuda.synchronize()
    start = time.monotonic()
    while elapsed < plan.seconds:
        progress = steps / smoke_steps if smoke else elapsed / plan.seconds
        rate = runner.schedule(steps, progress)
        for index in data.sample(8):
            stats.add_(graphs[index].execute())
            geometry = data.sizes[index]
            pixels += geometry.batch * geometry.crop_height * geometry.crop_width
            count += geometry.batch
            updates += 1
            steps += 1
        runner.average.update(runner.model)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        checkpoint = not smoke and elapsed >= next_save and elapsed < plan.seconds - 10
        if smoke or checkpoint or elapsed >= next_report or elapsed >= plan.seconds:
            scores = dict(zip(MEASUREMENTS, (stats / updates).tolist(), strict=True))
            if not all(map(math.isfinite, scores.values())):
                raise FloatingPointError((steps, scores))
            scores.update(
                lr=rate,
                images_per_second=count / elapsed,
                megapixels_per_second=pixels / elapsed / 1e6,
            )
            print(steps, round(elapsed, 2), scores, flush=True)
            if writer:
                for key, value in scores.items():
                    writer.add_scalar("train/" + key, value, steps)
            next_report = elapsed + 30
            stats.zero_()
            updates = 0
            if not smoke and controls.stop_request.exists():
                stopped = True
                break
        if checkpoint:
            name = f"minute_{next_save // 60:04d}"
            save(runner.model, plan, folder, name, steps)
            save(runner.average.ema_model, plan, folder, name + "_ema", steps)
            snapshots.append(dict(steps=steps, seconds=elapsed, name=name))
            current = summary()
            publish(folder / "progress.json", current)
            publish(folder / "checkpoints" / f"{name}.json", current)
            next_save += interval
        if smoke and steps >= smoke_steps:
            break
    data.close()
    if writer:
        writer.close()
    final = signature(runner.model)
    if final == runner.initial:
        raise RuntimeError("No parameter update")
    result = summary() | dict(final=final, stopped=stopped)
    save(runner.model, plan, folder, "model", steps)
    save(runner.average.ema_model, plan, folder, "ema", steps)
    publish(folder / "training.json", result)
    print(json.dumps(result), flush=True)
