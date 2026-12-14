"""Adapt the exact AR09 class-conditional DiT to variable channel counts without changing its trunk."""

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch import nn

from stdev.paths import RESEARCH_DIRECTORY
from stdev.training.ema import ModelEMA

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
from common import BATCH, INFERENCE_BATCH, STEPS
from dit import DiT
from train import EMA, GROUP, LEARNING_RATE, Training

UPDATES = 15136
SECONDS = 300
BASE = 128
SUPPLEMENT = 64


def pack(codes: torch.Tensor) -> torch.Tensor:
    """[B,C,16,16] raw or standardized maps to [B,64,4*C] tokens by pixel unshuffle."""
    assert codes.shape[-2:] == (16, 16)
    return functional.pixel_unshuffle(codes, 2).flatten(2).transpose(1, 2).contiguous()


def unpack(tokens: torch.Tensor) -> torch.Tensor:
    """[B,64,4*C] tokens to [B,C,16,16] by pixel shuffle."""
    return functional.pixel_shuffle(tokens.transpose(1, 2).reshape(len(tokens), -1, 8, 8), 2)


def model_for(width: int, seed: int) -> DiT:
    """Keep the original time, position, label, block, and final conditioning parameters."""
    assert 0 < width <= BASE + 2 * SUPPLEMENT and width % 4 == 0
    torch.manual_seed(seed)
    model = DiT()
    if width == BASE:
        return model
    source = model.patch
    patch = nn.Linear(width, source.out_features)
    with torch.no_grad():
        common = min(BASE, width)
        patch.weight[:, :common].copy_(source.weight[:, :common])
        if width > BASE:
            generator = torch.Generator().manual_seed(seed + 1140)
            projection = torch.empty((source.out_features, SUPPLEMENT))
            bound = math.sqrt(6 / (source.out_features + BASE))
            projection.uniform_(-bound, bound, generator=generator)
            if width > BASE + SUPPLEMENT:
                tail = torch.empty_like(projection).uniform_(-bound, bound, generator=generator)
                projection = torch.cat((projection, tail), 1)
            patch.weight[:, BASE:].copy_(projection[:, : width - BASE])
        patch.weight.mul_(math.sqrt(BASE / width))
        patch.bias.zero_()
    model.patch = patch
    model.output = nn.Linear(model.output.in_features, width)
    nn.init.zeros_(model.output.weight)
    nn.init.zeros_(model.output.bias)
    return model


def trunk_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.named_parameters():
        if not name.startswith(("patch.", "output.")):
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def noise_like(
    count: int,
    width: int,
    generator: torch.Generator | None,
    extended: torch.Generator,
    tail: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [N,64,width] Gaussian noise with a common [N,64,128] prefix and independent 64-wide extensions."""
    shared = torch.randn((count, 64, BASE), device="cuda", generator=generator)
    if width <= BASE:
        return shared[:, :, :width], shared
    extra = torch.randn((count, 64, SUPPLEMENT), device="cuda", generator=extended)
    if width > BASE + SUPPLEMENT:
        assert tail is not None and width <= BASE + 2 * SUPPLEMENT
        last = torch.randn((count, 64, SUPPLEMENT), device="cuda", generator=tail)
        return torch.cat((shared, extra, last[:, :, : width - BASE - SUPPLEMENT]), -1), shared
    return torch.cat((shared, extra[:, :, : width - BASE]), -1), shared


class Probe(Training):
    """Fixed-shape rectified flow. All widths share the same primary random sequence."""

    def __init__(self, examples: torch.Tensor, labels: torch.Tensor, seed: int) -> None:
        """Training tokens [N,64,4*C] bf16 and labels [N] in 0..9 on CUDA."""
        self.width = examples.shape[-1]
        assert examples.shape[:2] == (len(labels), 64)
        self.model = model_for(self.width, seed).cuda()
        self.ema = ModelEMA(self.model, decay=EMA, warmup_updates=0)
        self.rate = torch.zeros((), device="cuda")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.rate,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=True,
            capturable=True,
        )
        self.examples = examples
        self.classes = labels
        self.steps = 0
        self.seconds = 0.0
        self.extended = torch.Generator(device="cuda").manual_seed(seed + 37)
        self.graph = torch.cuda.CUDAGraph()
        if self.width > BASE:
            self.graph.register_generator_state(self.extended)
        self.tail = None
        if self.width > BASE + SUPPLEMENT:
            self.tail = torch.Generator(device="cuda").manual_seed(seed + 73)
            self.graph.register_generator_state(self.tail)
        torch.cuda.manual_seed(seed + 1)
        for _ in range(5):
            self.step()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.metrics = self.step()
        self.graph.replay()
        draw = self.metrics[2:].clone()
        self.graph.replay()
        assert not torch.equal(self.metrics[2:], draw)
        for state in self.optimizer.state.values():
            for value in state.values():
                value.zero_()
        assert all(
            torch.equal(raw, smooth)
            for raw, smooth in zip(self.ema.model_params, self.ema.ema_params, strict=True)
        )
        torch.cuda.synchronize()

    def step(self) -> torch.Tensor:
        """One CUDA step returning [loss, grad norm, five random-draw controls] in FP32."""
        self.optimizer.zero_grad(set_to_none=True)
        index = torch.randint(len(self.examples), (BATCH,), device="cuda")
        clean = self.examples.index_select(0, index).float()
        classes = self.classes.index_select(0, index)
        noise, common = noise_like(BATCH, self.width, None, self.extended, self.tail)
        sigma = torch.randn(BATCH, device="cuda").sigmoid()
        state = clean.lerp(noise, sigma[:, None, None])
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            velocity = self.model(state, sigma, classes)
        loss = (velocity - (noise - clean)).square().mean()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(self.ema.ema_params, self.ema.model_params, 1 - EMA)
        return torch.stack(
            (
                loss.detach(),
                norm,
                index[0].float(),
                index[-1].float(),
                sigma[0],
                common[0, 0, 0],
                common[-1, -1, -1],
            )
        )

    def run(
        self, output: Path, smoke: bool = False, updates: int = UPDATES, seconds: int = SECONDS
    ) -> dict:
        """Save both matched-update and fixed-time EMA weights outside of timed training."""
        if smoke:
            updates, seconds = 128, 2
        assert updates % GROUP == 0 and seconds > 0
        result = dict(
            initial=self.weight_hash(),
            trunk=trunk_digest(self.model),
            parameters=sum(p.numel() for p in self.model.parameters()),
            batch=BATCH,
            ema=EMA,
            rate=LEARNING_RATE,
            points={},
        )
        self.seconds = 0.0
        torch.cuda.synchronize()
        started = time.monotonic()
        while self.steps < updates or self.seconds < seconds:
            self.advance(decay=1.0, warmup_steps=1000)
            self.seconds = time.monotonic() - started
            points = result["points"]
            store = []
            if self.steps == updates:
                store.append("matched")
            if self.seconds >= seconds and "timed" not in points:
                store.append("timed")
            if self.steps % 1024 == 0 or store:
                loss, norm = self.metrics[:2].tolist()
                if not math.isfinite(loss + norm):
                    raise FloatingPointError((self.steps, loss, norm))
                print(
                    self.steps,
                    round(self.seconds, 2),
                    round(loss, 5),
                    round(norm, 5),
                    store,
                    flush=True,
                )
            if store:
                paused = time.monotonic()
                path = output / (store[0] + ".pt")
                torch.save(self.ema.state_dict(), path)
                for key in store:
                    points[key] = dict(
                        steps=self.steps,
                        seconds=self.seconds,
                        draw=self.fingerprint(),
                        ema_file=path.name,
                        loss=loss,
                    )
                (output / "training.json").write_text(json.dumps(result, indent=2))
                torch.cuda.synchronize()
                started += time.monotonic() - paused
        return result


@torch.no_grad()
def generate(
    model: nn.Module, classes: torch.Tensor, seed: int = 810, shift: float = 1.0, steps: int = STEPS
) -> torch.Tensor:
    """CUDA class ids [N] in 0..9 to [N,C,16,16] standardized predictions with uniform Euler by default."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    extended = torch.Generator(device="cuda").manual_seed(seed + 37)
    tail = (
        torch.Generator(device="cuda").manual_seed(seed + 73)
        if model.patch.in_features > BASE + SUPPLEMENT
        else None
    )
    noise, _ = noise_like(len(classes), model.patch.in_features, generator, extended, tail)
    schedule = [shift * n / (steps + (shift - 1) * n) for n in range(steps + 1)]
    results = []
    with torch.autocast("cuda", torch.bfloat16):
        for state, target in zip(
            noise.split(INFERENCE_BATCH), classes.split(INFERENCE_BATCH), strict=True
        ):
            for step in range(steps, 0, -1):
                sigma = torch.full((len(state),), schedule[step], device="cuda")
                delta = schedule[step] - schedule[step - 1]
                state = state - model(state, sigma, target) * delta
            results.append(unpack(state))
    return torch.cat(results)


@torch.no_grad()
def denoising(
    model: nn.Module, labels: torch.Tensor, examples: torch.Tensor, channels: int
) -> dict:
    """Held-out [N,64,4*C] standardized tokens and [N] classes to errors at three noise fractions."""
    ids = torch.randperm(len(labels), generator=torch.Generator().manual_seed(411))[:1024].cuda()
    clean = examples[ids].float()
    generator = torch.Generator(device="cuda").manual_seed(412)
    extended = torch.Generator(device="cuda").manual_seed(449)
    tail = (
        torch.Generator(device="cuda").manual_seed(485)
        if 4 * channels > BASE + SUPPLEMENT
        else None
    )
    noise, _ = noise_like(len(ids), 4 * channels, generator, extended, tail)
    record = {}
    for fraction in (0.2, 0.5, 0.8):
        state = clean.lerp(noise, fraction)
        with torch.autocast("cuda", torch.bfloat16):
            velocity = torch.cat(
                [
                    model(x, torch.full((len(x),), fraction, device="cuda"), y)
                    for x, y in zip(state.split(128), labels[ids].split(128), strict=True)
                ]
            )
        error = (velocity - (noise - clean)).square().mean((0, 1))
        record[str(fraction)] = dict(
            all=float(error.mean()),
            first32=float(error[:128].mean()),
            extra=float(error[128:].mean()) if channels > 32 else None,
        )
    return record
