"""One independent DiT per GPU with synchronized training budgets and sampling seeds."""

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch import distributed, nn

from stdev.training.ema import ModelEMA

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    BATCH,
    DISPLAY,
    IMAGES,
    INFERENCE_BATCH,
    MINUTES,
    NUM_TRAIN,
    RESULTS,
    SAMPLES,
    SCRATCH,
    SEED,
    STEPS,
    TRAIN,
    VAE_NAMES,
    VALIDATION,
    VIEWS,
    cache_file,
    decode,
    get_vae,
    labels,
    pack,
    unpack,
    write_json,
)
from dit import DiT
from metrics import Evaluator, boundary, save_sheet

INTERVAL = 300
GROUP = 16
EMA = 0.999
LEARNING_RATE = 0.0003


class SharedClock:
    """The store synchronizes time and steps only. Each GPU owns its weights and metrics."""

    def __init__(self, rank: int, port: int) -> None:
        self.rank = rank
        self.store = distributed.TCPStore(
            "127.0.0.1", port, len(VAE_NAMES), rank == 0, timeout=timedelta(minutes=10)
        )

    def exchange(self, key: str, started: float = 0.0, check: str = "") -> float:
        self.store.set(f"{key}/{self.rank}", check or "ok")
        if self.rank == 0:
            keys = [f"{key}/{index}" for index in range(len(VAE_NAMES))]
            self.store.wait(keys)
            if check:
                values = self.store.multi_get(keys)
                assert len(set(values)) == 1, (key, values)
            self.store.set(f"{key}/time", str(time.monotonic() - started))
        return float(self.store.get(f"{key}/time"))

    def close(self) -> None:
        self.store.set(f"leaving/{self.rank}", "ok")
        if self.rank == 0:
            self.store.wait([f"leaving/{index}" for index in range(len(VAE_NAMES))])


class Training:
    """Fixed-shape flow matching with per-update EMA and fresh random draws on replay."""

    def __init__(self, data: dict) -> None:
        torch.manual_seed(SEED)
        self.model = DiT().cuda()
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
        self.examples = data["train"]
        self.classes = labels(TRAIN).cuda().repeat(VIEWS)
        assert self.examples.shape == (len(self.classes), 64, 128)
        self.steps = 0
        self.seconds = 0.0
        self.graph = torch.cuda.CUDAGraph()
        torch.cuda.manual_seed(SEED + 1)
        for _ in range(5):
            self.step()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.metrics = self.step()
        self.graph.replay()
        draw = self.metrics[2:].clone()
        self.graph.replay()
        assert not torch.equal(self.metrics[2:], draw)
        for state in self.optimizer.state.values():
            for tensor in state.values():
                tensor.zero_()
        assert all(
            torch.equal(raw, smooth)
            for raw, smooth in zip(self.ema.model_params, self.ema.ema_params, strict=True)
        )
        torch.cuda.synchronize()

    def step(self) -> torch.Tensor:
        """One random CUDA step to [loss, gradient norm, batch and noise fingerprints]."""
        self.optimizer.zero_grad(set_to_none=True)
        index = torch.randint(len(self.examples), (BATCH,), device="cuda")
        clean = self.examples.index_select(0, index).float()
        target_class = self.classes.index_select(0, index)
        noise = torch.randn_like(clean)
        sigma = torch.randn(BATCH, device="cuda").sigmoid()
        state = clean.lerp(noise, sigma[:, None, None])
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            velocity = self.model(state, sigma, target_class)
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
                noise[0, 0, 0],
                noise[-1, -1, -1],
            )
        )

    def fingerprint(self) -> str:
        return json.dumps([self.steps, self.metrics[2:].tolist()])

    def weight_hash(self) -> str:
        initial = hashlib.sha256()
        for parameter in self.model.parameters():
            initial.update(parameter.detach().cpu().numpy().tobytes())
        return initial.hexdigest()

    def advance(self, decay: float, warmup_steps: int) -> None:
        """One synchronized group of 16 AdamW and EMA updates."""
        warmup = min(1.0, (self.steps + GROUP) / warmup_steps)
        self.rate.fill_(LEARNING_RATE * warmup * decay)
        for _ in range(GROUP):
            self.graph.replay()
        self.steps += GROUP
        torch.cuda.synchronize()

    def segment(self, clock: SharedClock, stage: int, smoke: bool) -> None:
        duration = 4 if smoke else INTERVAL
        clock.exchange(f"begin/{stage}", check=self.fingerprint())
        started = time.monotonic()
        elapsed = 0.0
        next_report = 0.0
        while elapsed < duration:
            fraction = ((stage - 1) + elapsed / duration) / (2 if smoke else len(MINUTES))
            decay = max(0.1, min(1.0, 0.1 + 2.7 * (1 - fraction)))
            self.advance(decay, 96 if smoke else 1000)
            elapsed = clock.exchange(f"step/{self.steps}", started)
            if elapsed >= next_report or elapsed >= duration:
                loss, norm = self.metrics[:2].tolist()
                if not math.isfinite(loss + norm):
                    raise FloatingPointError((self.steps, loss, norm))
                print(
                    f"{self.seconds + elapsed:.2f}s {self.steps} steps  loss {loss:.5f}  norm {norm:.4f}",
                    flush=True,
                )
                next_report = elapsed + 30
        self.seconds += elapsed
        clock.exchange(f"end/{stage}", check=self.fingerprint())


def balanced_indices(target: torch.Tensor, count: int, seed: int) -> torch.Tensor:
    """CPU classes [N] in 0..9 to [10*count] randomly permuted class-balanced indices."""
    generator = torch.Generator().manual_seed(seed)
    chosen = []
    for category in range(10):
        candidates = torch.where(target == category)[0]
        chosen.append(candidates[torch.randperm(len(candidates), generator=generator)[:count]])
    return torch.cat(chosen)


@torch.no_grad()
def probe(data: dict, model: nn.Module, smoke: bool) -> dict:
    """Measure velocity MSE on matched train and held-out examples at fixed noise levels."""
    count = 8 if smoke else 100
    generator = torch.Generator(device="cuda").manual_seed(411)
    noise = torch.randn(10 * count, 64, 128, generator=generator, device="cuda")
    record = {}
    for split, folder in (("train", TRAIN), ("validation", VALIDATION)):
        target = labels(folder)
        index = balanced_indices(target, count, 192).cuda()
        classes = target.cuda()[index]
        if split == "train":
            clean = data["train"][index].float()
        else:
            clean = (
                pack((data["validation"][index] - data["center"]) / data["deviation"])
                .bfloat16()
                .float()
            )
        record[split] = {}
        for fraction in (0.2, 0.5, 0.8):
            state = clean.lerp(noise, fraction)
            with torch.autocast("cuda", torch.bfloat16):
                velocity = torch.cat(
                    [
                        model(
                            chunk, torch.full((len(chunk),), fraction, device="cuda"), labels_chunk
                        )
                        for chunk, labels_chunk in zip(
                            state.split(INFERENCE_BATCH),
                            classes.split(INFERENCE_BATCH),
                            strict=True,
                        )
                    ]
                )
            record[split][str(fraction)] = float((velocity - (noise - clean)).square().mean())
    return record


@torch.no_grad()
def generate(
    model: nn.Module, classes: torch.Tensor, seed: int, shift: float = 1.0
) -> torch.Tensor:
    """CUDA class ids [N] in 0..9 to standardized posterior means [N,32,16,16] by Euler."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    noise = torch.randn((len(classes), 64, 128), generator=generator, device="cuda")
    schedule = [shift * n / (STEPS + (shift - 1) * n) for n in range(STEPS + 1)]
    results = []
    with torch.autocast("cuda", torch.bfloat16):
        for state, target in zip(
            noise.split(INFERENCE_BATCH), classes.split(INFERENCE_BATCH), strict=True
        ):
            for step in range(STEPS, 0, -1):
                sigma = torch.full((len(state),), schedule[step], device="cuda")
                delta = schedule[step] - schedule[step - 1]
                state = state - model(state, sigma, target) * delta
            results.append(unpack(state))
    return torch.cat(results)


@torch.no_grad()
def evaluate(
    data: dict,
    vae: nn.Module,
    evaluator: Evaluator,
    output: Path,
    images: Path,
    minute: int,
    smoke: bool,
    model: nn.Module | None = None,
    seed: int = 810,
    shift: float = 1.0,
    check_edges: bool = False,
) -> dict:
    start = time.monotonic()
    name = data["vae"]
    target = labels(VALIDATION)
    permutation = torch.randperm(SAMPLES, generator=torch.Generator().manual_seed(710))
    if smoke:
        permutation = balanced_indices(target, 8, 710)
    classes = target[permutation].cuda()
    if model is not None:
        latents = generate(model, classes, seed, shift) * data["deviation"] + data["center"]
    else:
        latents = data["validation"][permutation.cuda()]
    batches = []
    for chunk in latents.split(64):
        pixels = decode(vae, chunk)
        evaluator.update(pixels)
        batches.append(pixels.mul(255).round().byte().permute(0, 2, 3, 1))
    rendered = torch.cat(batches).cpu().contiguous()
    classes_cpu = classes.cpu()
    tag = f"{minute:02d}min" if minute else "roundtrip"
    extra = shift != 1.0 or seed != 810
    if extra:
        tag += f"_seed{seed}_shift{shift:g}"
    record = evaluator.compute(classes, None if smoke else output / f"{tag}_features.pt")
    record.update(boundary(rendered))
    if check_edges:
        from edges import measure

        record["coherent_jumps"] = measure(rendered.numpy())
    if model is not None:
        record.update(sampling_seed=seed, shift=shift)
    if model is not None and not extra:
        record["velocity_mse"] = probe(data, model, smoke)
    if minute == MINUTES[-1] and not smoke and not extra:
        np.save(output / "samples.npy", rendered.numpy())
        np.save(output / "labels.npy", classes_cpu.numpy())
    title = f"{DISPLAY.get(name, name)}   ·   {tag}   ·   FID {record['fid']:.2f}"
    save_sheet(images / name / f"{tag}.png", rendered, classes_cpu, title)
    record["evaluation_seconds"] = time.monotonic() - start
    return record


def run(rank: int, port: int, smoke: bool) -> None:
    name = VAE_NAMES[rank]
    root = SCRATCH / "smoke" if smoke else RESULTS
    images = root / "images" if smoke else IMAGES / "dit"
    output = root / name
    output.mkdir(parents=True, exist_ok=True)
    clock = SharedClock(rank, port)
    vae = get_vae(name).eval().requires_grad_(False)
    evaluator = Evaluator()
    data = torch.load(cache_file(name), weights_only=True, map_location="cuda")
    assert name == data["vae"]
    assert (
        data["dataset_sha256"] == hashlib.sha256((TRAIN / "manifest.json").read_bytes()).hexdigest()
    )
    assert len(data["train"]) == NUM_TRAIN * VIEWS
    baseline = evaluate(data, vae, evaluator, output, images, 0, smoke)
    print("Roundtrip", name, baseline, flush=True)
    trainer = Training(data)
    initial = trainer.weight_hash()
    clock.exchange("initial", check=initial)
    record = dict(
        vae=name,
        parameters=sum(p.numel() for p in trainer.model.parameters()),
        batch=BATCH,
        seed=SEED,
        initial_sha256=initial,
        ema=EMA,
        euler_steps=STEPS,
        sampling_seed=810,
        roundtrip=baseline,
        points=[],
    )
    for stage, minute in enumerate(MINUTES[:2] if smoke else MINUTES, start=1):
        trainer.segment(clock, stage, smoke)
        if not smoke:
            torch.save(trainer.ema.state_dict(), output / f"{minute:02d}min.pt")
        point = evaluate(data, vae, evaluator, output, images, minute, smoke, trainer.ema.ema_model)
        point.update(
            minute=minute,
            steps=trainer.steps,
            samples_seen=trainer.steps * BATCH,
            training_seconds=trainer.seconds,
            draw=trainer.fingerprint(),
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        )
        record["points"].append(point)
        write_json(output / "metrics.json", record)
        print("Evaluation", name, point, flush=True)
        clock.exchange(f"metrics/{minute}")
        if rank == 0:
            from plot import compare

            compare(root, images, minute)
        clock.exchange(f"plotted/{minute}")
    clock.close()
    if not smoke:
        extra = []
        for seed, shift in ((811, 1.0), (810, 0.5), (810, 2.0)):
            result = evaluate(
                data,
                vae,
                evaluator,
                output,
                images,
                MINUTES[-1],
                smoke,
                trainer.ema.ema_model,
                seed,
                shift,
            )
            extra.append(result)
            write_json(output / "sensitivity.json", dict(vae=name, points=extra))
            print("Sampling check", name, result, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True, choices=range(len(VAE_NAMES)))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.rank, args.port, args.smoke)


if __name__ == "__main__":
    main()
