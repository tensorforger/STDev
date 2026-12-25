"""Fixed-update fine-tuning through the frozen High decoder using the matched AR12 objective."""

import hashlib
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from crops_v1 import crop_spatial, enlarge, translate
from data_v1 import Batch, Mixture
from interface import Plan
from routes import (
    FrozenAy,
    Translation,
    Upscale,
    checkpoint,
    export,
    initial_translator,
    initial_upscaler,
)
from torch import Tensor, nn
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import MODELS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.training.ema import ModelEMA

sys.path.append(str(RESEARCH_DIRECTORY / "ar12_taiga"))
from distribution_v1 import Distribution
from jitter_v1 import Jitter
from reconstruction_v1 import optimizer_for, signature
from texture_v1 import Objective
from warmup_v1 import prewarm_all

TAGS = (
    "loss",
    "pixel",
    "feature",
    "generator",
    "hinge",
    "distribution",
    "semantic",
    "auxiliary",
    "norm",
    "critic_norm",
    "psnr",
)
DEFAULTS = dict(
    critic="features",
    representation="dino",
    distribution=0.2,
    jitter=16,
    pixel=0.65,
    perceptual=0.25,
    gram=0.6,
    adversarial=0.01,
)


def publish(path: Path, data: dict) -> None:
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


class Update:
    """The only trainable inference components are explicitly listed in active."""

    def __init__(self, plan: Plan) -> None:
        self.plan = plan
        self.options = {**DEFAULTS, **plan.options}
        self.ay = FrozenAy()
        self.translator = None
        self.upscaler = None
        self.active = {}
        self.fixed = {"ayvae": self.ay}
        if plan.source != "ay" and not self.options.get("pretranslated"):
            path = (
                initial_translator(plan.source, plan.calls)
                if plan.translator is None
                else checkpoint(
                    plan.translator, "translator", self.options.get("translator_weights", "ema")
                )
            )
            self.translator = Translation(path, plan.train_translation)
            if plan.calls != self.translator.calls:
                raise ValueError(path)
            if plan.train_translation:
                self.active["translator"] = self.translator
            else:
                self.fixed["translator"] = self.translator.model
        if plan.task != "translator":
            path = (
                initial_upscaler(plan.size)
                if plan.upscaler is None
                else checkpoint(
                    plan.upscaler, "upscaler", self.options.get("upscaler_weights", "ema")
                )
            )
            self.upscaler = Upscale(path, plan.train_upscale)
            self.upscaler.model.checkpointed_blocks = self.options.get("checkpointed", 0)
            if plan.train_upscale:
                self.active["upscaler"] = self.upscaler
            else:
                self.fixed["upscaler"] = self.upscaler.model
        if not self.active or (plan.train_translation and self.translator is None):
            raise ValueError(plan)
        self.model = nn.ModuleDict({k: v.model for k, v in self.active.items()})
        self.average = ModelEMA(self.model, decay=self.options.get("ema", 0.98), warmup_updates=12)
        torch.manual_seed(plan.seed + 2000)
        perceptual = Objective(self.options, self.options["gram"]).to(
            device="cuda", memory_format=torch.channels_last
        )
        self.distribution = Distribution(perceptual, self.options).cuda()
        self.objective = Jitter(self.distribution, plan)
        self.critic = perceptual.critic
        self.rate, self.critic_rate, self.adversarial, self.live = [
            torch.zeros((), device="cuda") for _ in range(4)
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
        self.parameters = [p for p in self.model.parameters() if p.requires_grad]
        if any(p.requires_grad for m in self.fixed.values() for p in m.parameters()):
            raise RuntimeError("Invalid frozen parameter")

    def schedule(self, step: int, steps: int) -> float:
        progress = step / steps
        hold = self.options.get("hold", 0.5)
        strength = min(1.0, (step + 8) / self.plan.warmup) * max(
            0.01, min(1.0, (1 - progress) / (1 - hold))
        )
        rate = self.plan.rate * strength
        self.rate.fill_(rate)
        self.live.fill_(1)
        self.objective.active.fill_(1)
        self.distribution.moments.active.fill_(1)
        self.critic_rate.fill_(self.options.get("critic_rate", 2.5e-5) * strength)
        ramp = (progress - self.options.get("critic_start", 0.05)) / self.options.get("ramp", 0.1)
        self.adversarial.fill_(self.options["adversarial"] * min(1.0, max(0.0, ramp)))
        return rate

    def noise(self, batch: int, channels: int, side: int, translation: bool = False) -> Tensor:
        """FP32 [B,C,H,W] Gaussian draws, zero during graph parity checks and for translator opacity."""
        draws = torch.randn(batch, channels, side, side, device="cuda") * self.live
        if translation:
            draws[:, 32:] = 0
        return draws

    def source(self, batch: Batch) -> Tensor:
        """Frozen or trainable translation of a full frame into raw Ay [B,48,h,w]."""
        raw = batch.codes.float()
        if self.translator is not None:
            side = batch.size.side // batch.size.factor // 8
            noise = self.noise(len(raw), 48 if self.translator.rgba else 32, side, True)
            raw = self.translator(raw, noise, self.options.get("gradient_calls", 1))
        return self.ay.complete(raw)

    def render(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Produce raw Ay predictions [B,C,h,w] for the target window and a scalar auxiliary cost."""
        size = batch.size
        side = size.crop // 8
        if size.mode == "translate":
            channels = 48 if self.translator.rgba else 32
            noise = self.noise(size.batch, channels, side, True)
            raw = translate(
                self.translator,
                batch.codes.float(),
                noise,
                batch.origins,
                self.options.get("gradient_calls", 1),
            )
        elif size.mode == "single":
            source = self.source(batch)
            noise = self.noise(size.batch, 48, side)
            raw = enlarge(self.upscaler, source, noise, batch.origins)
        else:
            raise ValueError(size.mode)
        return raw, raw.new_zeros(())

    def paired(self, batch: Batch, raw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return signed RGB prediction/target [B,3,H,W] and a scalar opacity constraint."""
        truth = batch.image.permute(0, 3, 1, 2).float().div(127.5).sub(1)
        prediction = self.ay(raw, batch.size.alpha)
        if batch.size.alpha:
            opacity = (prediction[:, 3:] + 1) * 0.5
            reference = (truth[:, 3:] + 1) * 0.5
            penalty = (opacity - reference).abs().mean() * self.options.get("alpha", 3.0)
            fill = (torch.rand(len(raw), 3, 1, 1, device="cuda") * 2 - 1) * self.live
            return (
                (prediction[:, :3] - fill) * opacity + fill,
                (truth[:, :3] - fill) * reference + fill,
                penalty,
            )
        penalty = raw.new_zeros(())
        if raw.shape[1] == 48:
            stats = self.upscaler.stats if self.upscaler is not None else self.translator.stats
            opaque = self.ay.alpha(batch.size.side // 8, batch.size.side // 8)
            alpha = crop_spatial(
                opaque.expand(len(raw), -1, -1, -1), batch.origins, *raw.shape[-2:], 8
            )
            penalty = ((raw[:, 32:] - alpha) / stats["scale"][:, 32:]).abs().mean()
            penalty = penalty * self.options.get("opaque", 0.01)
        return prediction, truth, penalty

    def objective_terms(self, batch: Batch) -> tuple[Tensor, ...]:
        """Return scalar objective components in signed RGB coordinates and a dB diagnostic."""
        raw, auxiliary = self.render(batch)
        prediction, truth, opacity = self.paired(batch, raw)
        pixel = (prediction - truth).abs().mean()
        feature, generator, hinge, distribution, semantic = self.objective(prediction, truth)
        psnr = -10 * ((prediction.detach() - truth).square().mean() / 4).clamp_min(1e-12).log10()
        return pixel, feature, generator, hinge, distribution, semantic, auxiliary + opacity, psnr

    def step(self, batch: Batch) -> Tensor:
        """A complete captured optimizer update returning a detached vector of eleven scalar metrics."""
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            pixel, feature, generator, hinge, distribution, semantic, auxiliary, psnr = (
                self.objective_terms(batch)
            )
        loss = (
            self.options["pixel"] * pixel
            + self.options["perceptual"] * feature
            + self.adversarial * generator
            + self.objective.band * distribution
            + self.objective.quantile * semantic
            + auxiliary
        )
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.parameters, 1.0)
        critic_norm = loss.new_zeros(())
        if self.critic is not None:
            hinge.backward()
            critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.challenger.step()
        self.optimizer.step()
        return torch.stack(
            (
                loss,
                pixel,
                feature,
                generator,
                hinge,
                distribution,
                semantic,
                auxiliary,
                norm,
                critic_norm,
                psnr,
            )
        ).detach()

    def fingerprints(self) -> dict:
        return {k: signature(m) for k, m in {**self.fixed, **self.model}.items()}

    def save(self, directory: Path, step: int, weights: str) -> None:
        for name, component in self.active.items():
            model = self.average.ema_model[name] if weights == "ema" else component.model
            export(
                directory / f"{name}_{weights}.safetensors",
                component.path,
                model,
                component.stats,
                dict(plan=asdict(self.plan), part=name, step=step, weights=weights),
            )


def run(plan: Plan, smoke: bool, update: type[Update], mixture: type[Mixture]) -> None:
    """Measure only fully warmed updates and hash all fixed and trainable networks."""
    torch.manual_seed(plan.seed)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    folder = plan.output(smoke)
    if not smoke and (folder / "training.json").exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True, exist_ok=True)
    publish(folder / "plan.json", asdict(plan))
    steps = 24 if smoke else plan.steps
    data = mixture(plan)
    trainer = update(plan)
    before = trainer.fingerprints()
    active = sum(p.numel() for p in trainer.parameters)
    print(plan.name, active, before, flush=True)
    graphs = prewarm_all(trainer, data)
    writer = None if smoke else SummaryWriter(str(folder / "tensorboard"))
    order = hashlib.sha256()
    trace = []
    metrics = torch.zeros(len(TAGS), device="cuda")
    measured = count = pixels = 0
    torch.cuda.synchronize()
    begin = time.monotonic()
    for step in range(0, steps, 8):
        rate = trainer.schedule(step, steps)
        indices = data.sample(8)
        order.update(bytes(indices))
        for index in indices:
            metrics.add_(graphs[index].execute())
            size = data.sizes[index]
            count += size.batch
            pixels += size.batch * size.crop**2
            measured += 1
        trainer.average.update(trainer.model)
        torch.cuda.synchronize()
        completed = step + 8
        if completed in (8, 24, steps) or completed % 200 == 0:
            values = dict(zip(TAGS, (metrics / measured).tolist(), strict=True))
            if not all(map(math.isfinite, values.values())) or values["norm"] <= 0:
                raise FloatingPointError(values)
            elapsed = time.monotonic() - begin
            record = dict(
                step=completed, seconds=elapsed, mpx_per_s=pixels / 1e6 / elapsed, lr=rate, **values
            )
            trace.append(record)
            print(json.dumps(record), flush=True)
            if writer:
                for key, value in record.items():
                    writer.add_scalar("train/" + key, value, completed)
            if completed == 24:
                publish(folder / "preflight.json", dict(initial=before, active=active, trace=trace))
            measured = 0
            metrics.zero_()
    seconds = time.monotonic() - begin
    breakdown = data.close()
    if writer:
        writer.close()
    after = trainer.fingerprints()
    changed = {k for k in before if before[k] != after[k]}
    if changed != set(trainer.active) or sum(breakdown["samples_per_input"].values()) != count:
        raise RuntimeError((before, after, changed, count, breakdown))
    report = dict(
        steps=steps,
        seconds=seconds,
        samples=count,
        pixels=pixels,
        active=active,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        initial=before,
        final=after,
        trace=trace,
        order=order.hexdigest(),
        **breakdown,
    )
    if not smoke:
        trainer.save(folder / "checkpoints", steps, "ema")
        if plan.options.get("save_raw", True):
            trainer.save(folder / "checkpoints", steps, "raw")
    publish(folder / "training.json", report)
    print("Verified", plan.name, sorted(changed), count, seconds, flush=True)


def train(plan: Plan, smoke: bool) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(plan, smoke, Update, Mixture)
