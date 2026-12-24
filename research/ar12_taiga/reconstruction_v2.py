"""Controlled texture and adversarial comparisons on fixed native means."""

import json
import math
import time
from dataclasses import asdict

import torch
from interface import Plan
from multiscale_v1 import FrameBatch, unpack_frame
from photos import Batch, Photos, unpack
from reconstruction_v1 import capture, optimizer_for, save, signature
from texture_v1 import Objective
from torch import Tensor, nn
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import MODELS_DIRECTORY
from stdev.training.ema import ModelEMA

TAGS = (
    "loss",
    "l1",
    "features",
    "band",
    "sorted",
    "generator",
    "hinge",
    "norm",
    "critic_norm",
    "psnr",
)


class Update:
    """Capture one complete optimization step including a separately scheduled critic."""

    def __init__(self, plan: Plan) -> None:
        self.plan = plan
        layout = dict(device="cuda", memory_format=torch.channels_last)
        self.model = plan.build().to(**layout).train()
        self.initial = signature(self.model)
        self.average = ModelEMA(self.model, decay=plan.options.get("ema", 0.98), warmup_updates=12)
        torch.manual_seed(plan.seed + 2000)
        self.objective = Objective(plan.options, plan.gram).to(**layout)
        self.critic = self.objective.critic
        self.rate, self.critic_rate, self.adversarial = [
            torch.zeros((), device="cuda") for _ in range(3)
        ]
        self.optimizer = optimizer_for(self.model, self.rate)
        self.modules = [self.model]
        self.optimizers = [self.optimizer]
        if self.critic is not None:
            self.challenger = torch.optim.AdamW(
                self.critic.parameters(),
                lr=self.critic_rate,
                betas=(0.5, 0.99),
                weight_decay=0.01,
                fused=True,
                capturable=True,
            )
            self.modules.append(self.critic)
            self.optimizers.append(self.challenger)

    def schedule(self, steps: int, progress: float) -> float:
        hold = self.plan.options.get("hold", 0.5)
        decay = max(0.01, min(1.0, (1 - progress) / (1 - hold)))
        warmup = min(1.0, (steps + 8) / self.plan.warmup)
        lr = self.plan.rate * decay * warmup
        self.rate.fill_(lr)
        if self.critic is not None:
            self.critic_rate.fill_(self.plan.options.get("critic_rate", 0.000025) * decay * warmup)
            begin = self.plan.options.get("critic_start", 0.05)
            duration = self.plan.options.get("ramp", 0.1)
            share = min(1.0, max(0.0, (progress - begin) / duration))
            self.adversarial.fill_(self.plan.options.get("adversarial", 0.01) * share)
        return lr

    def step(self, batch: Batch | FrameBatch) -> Tensor:
        """Update from byte RGB and FP16 local/full codes. Return detached scalar metrics [10]."""
        self.optimizer.zero_grad(set_to_none=True)
        if self.critic is not None:
            self.challenger.zero_grad(set_to_none=True)
        origins = None
        if isinstance(batch, FrameBatch):
            image, codes, frame, origins = unpack_frame(batch)
        else:
            image, codes, frame = unpack(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            if origins is not None and hasattr(self.model, "decode_crop"):
                prediction = self.model.decode_crop(codes, frame, origins).float()
            else:
                prediction = self.model(codes, frame).float()
            pixel = (prediction - image).abs().mean()
            distance, generator, hinge, band, sliced = self.objective(prediction, image)
        loss = (
            self.plan.options.get("pixel", 1.0) * pixel
            + self.plan.perceptual * distance
            + self.adversarial * generator
            + self.objective.band * band
            + self.objective.quantile * sliced
        )
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        critic_norm = pixel.new_zeros(())
        if self.critic is not None:
            hinge.backward()
            critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.challenger.step()
        self.optimizer.step()
        psnr = -10 * ((prediction.detach() - image).square().mean() / 4).log10()
        return torch.stack(
            (loss, pixel, distance, band, sliced, generator, hinge, norm, critic_norm, psnr)
        ).detach()


def train(plan: Plan, smoke: bool) -> None:
    torch.manual_seed(plan.seed)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    folder = plan.output(smoke)
    print(json.dumps(asdict(plan)), flush=True)
    source = Photos(plan)
    buffers = source.load()
    runner = Update(plan)
    graph, metrics = capture(lambda: runner.step(buffers), runner.modules, runner.optimizers)
    writer = None if smoke else SummaryWriter(str(folder / "tensorboard"))
    parameters = sum(p.numel() for p in runner.model.parameters())
    print(
        "parameters", parameters, "initial", runner.initial, "warmup", metrics.tolist(), flush=True
    )
    torch.cuda.synchronize()
    start = time.monotonic()
    elapsed, next_report = 0.0, 0.0
    steps = 0
    halfway = None
    while elapsed < plan.seconds:
        progress = steps / 32 if smoke else elapsed / plan.seconds
        learning_rate = runner.schedule(steps, progress)
        for _ in range(8):
            source.load(buffers)
            graph.replay()
            steps += 1
        runner.average.update(runner.model)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        if elapsed >= next_report or elapsed >= plan.seconds or smoke:
            values = dict(zip(TAGS, metrics.tolist(), strict=True))
            if not all(map(math.isfinite, values.values())):
                raise FloatingPointError((steps, values))
            values.update(lr=learning_rate, images_per_second=steps * plan.batch / elapsed)
            print(steps, round(elapsed, 2), values, flush=True)
            if writer:
                for key, value in values.items():
                    writer.add_scalar("train/" + key, value, steps)
            next_report = elapsed + 30
        if not smoke and halfway is None and progress >= 0.5:
            save(runner.model, plan, folder, "half", steps)
            halfway = dict(steps=steps, seconds=elapsed)
        if smoke and steps >= 32:
            break
    source.close()
    if writer:
        writer.close()
    final = signature(runner.model)
    if final == runner.initial:
        raise RuntimeError("No parameter update")
    summary = dict(
        seconds=elapsed,
        steps=steps,
        samples=steps * plan.batch,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        parameters=parameters,
        initial=runner.initial,
        final=final,
        last=values,
        halfway=halfway,
    )
    save(runner.model, plan, folder, "model", steps)
    save(runner.average.ema_model, plan, folder, "ema", steps)
    (folder / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
