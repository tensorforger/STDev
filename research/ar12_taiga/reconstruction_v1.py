"""Direct supervised reconstruction with the AR9 perceptual and texture objective."""

import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
from interface import Plan
from photos import Photos, unpack
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import MODELS_DIRECTORY
from stdev.pipelines.vae.loss import distance_vgg
from stdev.training.ema import ModelEMA


def signature(model: nn.Module) -> str:
    """Fingerprint the complete set of trainable parameters before and after warmup."""
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(parameter.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def save(model: nn.Module, plan: Plan, folder: Path, name: str, steps: int) -> None:
    """Preserve FP32 decoder weights only. Every checkpoint records its recipe."""
    path = folder / "checkpoints" / f"{name}.safetensors"
    temporary = path.with_suffix(".tmp")
    parameters = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(
        parameters,
        temporary,
        metadata={
            "taiga.plan": json.dumps(asdict(plan)),
            "taiga.steps": str(steps),
            "taiga.weights": name,
        },
    )
    temporary.replace(path)


def capture(
    step: Callable[[], Tensor], modules: list[nn.Module], optimizers: list[torch.optim.Optimizer]
) -> tuple[torch.cuda.CUDAGraph, Tensor]:
    """Warm up at zero learning rate. Return a graph with a detached FP32 metric vector [M]."""
    initial = [signature(model) for model in modules]
    for _ in range(4):
        step()
    if not all(
        p.grad is not None for model in modules for p in model.parameters() if p.requires_grad
    ):
        raise RuntimeError("Missing decoder gradients")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        metrics = step()
    graph.replay()
    if not torch.isfinite(metrics).all() or [signature(model) for model in modules] != initial:
        raise RuntimeError("Nonfinite metric or parameters changed at zero rate")
    for optimizer in optimizers:
        for state in optimizer.state.values():
            for value in state.values():
                value.zero_()
    return graph, metrics


def optimizer_for(model: nn.Module, rate: Tensor) -> torch.optim.AdamW:
    """A captured fused optimizer controlled by a mutable scalar CUDA learning rate."""
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=rate,
        betas=(0.9, 0.99),
        weight_decay=0.01,
        fused=True,
        capturable=True,
    )


def train(plan: Plan, smoke: bool) -> None:
    torch.manual_seed(plan.seed)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    folder = plan.output(smoke)
    print(json.dumps(asdict(plan)), flush=True)
    source = Photos(plan)
    buffers = source.load()
    layout = dict(device="cuda", memory_format=torch.channels_last)
    model = plan.build().to(**layout).train()
    initial = signature(model)
    average = ModelEMA(model, decay=0.98, warmup_updates=12)
    perceptual = _LPIPS(net="vgg").eval().requires_grad_(False).to(**layout)
    rate = torch.zeros((), device="cuda")
    optimizer = optimizer_for(model, rate)
    tags = ("loss", "l1", "perceptual", "norm", "psnr")

    def step() -> Tensor:
        """One update from clean means. Return five detached FP32 scalars [5]."""
        optimizer.zero_grad(set_to_none=True)
        rgb, codes, complete = unpack(buffers)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            predicted = model(codes, complete).float()
            pixel = (predicted - rgb).abs().mean()
            features = distance_vgg(perceptual, predicted, rgb, gram=plan.gram)
        loss = pixel + plan.perceptual * features
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        psnr = -10 * ((predicted.detach() - rgb).square().mean() / 4).log10()
        return torch.stack((loss, pixel, features, norm, psnr)).detach()

    graph, metrics = capture(step, [model], [optimizer])
    writer = None if smoke else SummaryWriter(str(folder / "tensorboard"))
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print("parameters", parameters, "initial", initial, "warmup", metrics.tolist(), flush=True)
    torch.cuda.synchronize()
    start = time.monotonic()
    elapsed, next_report = 0.0, 0.0
    steps = 0
    halfway = None
    while elapsed < plan.seconds:
        progress = steps / 32 if smoke else elapsed / plan.seconds
        decay = max(0.01, min(1.0, 2 * (1 - progress)))
        learning_rate = plan.rate * decay * min(1.0, (steps + 8) / plan.warmup)
        rate.fill_(learning_rate)
        for _ in range(8):
            source.load(buffers)
            graph.replay()
            steps += 1
        average.update(model)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        if elapsed >= next_report or elapsed >= plan.seconds or smoke:
            values = dict(zip(tags, metrics.tolist(), strict=True))
            if not all(map(math.isfinite, values.values())):
                raise FloatingPointError((steps, values))
            values.update(lr=learning_rate, images_per_second=steps * plan.batch / elapsed)
            print(steps, round(elapsed, 2), values, flush=True)
            if writer:
                for key, value in values.items():
                    writer.add_scalar("train/" + key, value, steps)
            next_report = elapsed + 30
        if not smoke and halfway is None and progress >= 0.5:
            save(model, plan, folder, "half", steps)
            halfway = dict(steps=steps, seconds=elapsed)
        if smoke and steps >= 32:
            break
    source.close()
    if writer:
        writer.close()
    final = signature(model)
    if final == initial:
        raise RuntimeError("No parameter update")
    summary = dict(
        seconds=elapsed,
        steps=steps,
        samples=steps * plan.batch,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        parameters=parameters,
        initial=initial,
        final=final,
        last=values,
        halfway=halfway,
    )
    save(model, plan, folder, "model", steps)
    save(average.ema_model, plan, folder, "ema", steps)
    (folder / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
