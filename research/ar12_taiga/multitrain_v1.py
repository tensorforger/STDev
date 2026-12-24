"""Single-device multi-resolution decoder training with validated static CUDA graphs."""

import json
import math
import time
from dataclasses import asdict, dataclass

import torch
from interface import Plan
from multiscale_v1 import FrameBatch, Mixture, Stage
from reconstruction_v1 import save, signature
from reconstruction_v2 import TAGS, Update
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import MODELS_DIRECTORY


@dataclass
class Capture:
    """Fixed addresses for one shape. Scratch storage is shared across sequential replays."""

    graph: torch.cuda.CUDAGraph
    buffers: FrameBatch
    metrics: Tensor
    stage: Stage

    def execute(self) -> Tensor:
        """Transfer one frame batch and train. Detached FP32 scalar measurements [10]."""
        self.stage.load(self.buffers)
        self.graph.replay()
        return self.metrics


def prepare(update: Update, data: Mixture) -> list[Capture]:
    """Warm every shape at zero LR and validate identical losses across changes in replay order."""
    pool = torch.cuda.graph_pool_handle()
    frozen = [signature(module) for module in update.modules]
    graphs = {}
    expected = {}
    for index in sorted(
        range(len(data.sizes)),
        key=lambda i: data.sizes[i].batch * data.sizes[i].crop_height * data.sizes[i].crop_width,
        reverse=True,
    ):
        stage = data.stages[index]
        buffers = stage.load()
        for _ in range(3):
            metrics = update.step(buffers)
        expected[index] = metrics.clone()
        for module in update.modules:
            if any(p.requires_grad and p.grad is None for p in module.parameters()):
                raise RuntimeError("An active parameter has no gradient")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=torch.cuda.current_stream()):
            measures = update.step(buffers)
        graphs[index] = Capture(graph, buffers, measures, stage)
        graph.replay()
        torch.cuda.synchronize()
        print(
            "captured",
            stage.size.label,
            stage.size.batch,
            "peak GiB",
            torch.cuda.max_memory_allocated() / 2**30,
            flush=True,
        )
    order = [*range(len(graphs)), *reversed(range(len(graphs)))]
    for index in order:
        current = graphs[index]
        current.graph.replay()
        actual = current.metrics.clone()
        if not torch.isfinite(actual).all():
            raise FloatingPointError(data.sizes[index], actual)
        torch.testing.assert_close(actual, expected[index], rtol=0.005, atol=0.0002)
    if [signature(module) for module in update.modules] != frozen:
        raise RuntimeError("Parameters changed during zero-rate warmup")
    for optimizer in update.optimizers:
        for state in optimizer.state.values():
            for value in state.values():
                value.zero_()
    return [graphs[index] for index in range(len(graphs))]


def train(
    plan: Plan,
    smoke: bool,
    operation: type[Update] = Update,
    dataset: type[Mixture] = Mixture,
    tags: tuple[str, ...] = TAGS,
) -> None:
    torch.manual_seed(plan.seed)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    folder = plan.output(smoke)
    print(json.dumps(asdict(plan)), flush=True)
    data = dataset(plan)
    runner = operation(plan)
    if plan.options.get("prewarm_all", False):
        from warmup_v1 import prewarm_all

        graphs = prewarm_all(runner, data)
    else:
        graphs = prepare(runner, data)
    writer = None if smoke else SummaryWriter(str(folder / "tensorboard"))
    parameters = sum(p.numel() for p in runner.model.parameters())
    print("parameters", parameters, "initial", runner.initial, flush=True)
    torch.cuda.synchronize()
    start = time.monotonic()
    elapsed, next_report = 0.0, 0.0
    interval = plan.options.get("save_interval", max(600, plan.seconds / 2))
    next_save = interval
    steps, pixels, count = 0, 0, 0
    snapshots = []
    stats = torch.zeros(len(tags), device="cuda")
    updates = 0
    smoke_steps = plan.options.get("smoke_steps", 48)
    while elapsed < plan.seconds:
        progress = steps / smoke_steps if smoke else elapsed / plan.seconds
        learning_rate = runner.schedule(steps, progress)
        for index in data.sample(8):
            values = graphs[index].execute()
            stats.add_(values)
            updates += 1
            size = data.sizes[index]
            pixels += size.batch * size.crop_height * size.crop_width
            count += size.batch
            steps += 1
        runner.average.update(runner.model)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        if elapsed >= next_report or elapsed >= plan.seconds or smoke:
            scores = dict(zip(tags, (stats / updates).tolist(), strict=True))
            if not all(map(math.isfinite, scores.values())):
                raise FloatingPointError((steps, scores))
            scores.update(
                lr=learning_rate,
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
        if not smoke and elapsed >= next_save and elapsed < plan.seconds - 10:
            name = f"minute_{round(next_save / 60):04d}"
            save(runner.model, plan, folder, name, steps)
            save(runner.average.ema_model, plan, folder, name + "_ema", steps)
            snapshots.append(dict(steps=steps, seconds=elapsed, name=name))
            next_save += interval
        if smoke and steps >= smoke_steps:
            break
    breakdown = data.close()
    if sum(breakdown["samples_per_source"].values()) != count:
        raise RuntimeError((count, breakdown))
    if writer:
        writer.close()
    final = signature(runner.model)
    if final == runner.initial:
        raise RuntimeError("No parameter update")
    summary = dict(
        seconds=elapsed,
        steps=steps,
        samples=count,
        pixels=pixels,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        parameters=parameters,
        initial=runner.initial,
        final=final,
        last=scores,
        snapshots=snapshots,
        **breakdown,
    )
    save(runner.model, plan, folder, "model", steps)
    save(runner.average.ema_model, plan, folder, "ema", steps)
    (folder / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
