"""Measure held-out signal from a small head on a fixed decoder's DINOv2-S maps."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
sys.path.insert(0, str(PHASE))
sys.path.insert(0, str(Path(__file__).parent))
from crop_probe import render_region
from gradient_probe import describe, pairs
from jitter_v1 import shift_rgb
from teaching_v1 import Semantic, render
from token_v1 import maps, token_critic

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name / "tokens"


@torch.no_grad()
def reconstruct(
    source: str, model: nn.Module, start: int, count: int, shifts: Tensor
) -> tuple[Tensor, Tensor]:
    """Per-image [N,2] integer offsets to shifted real and generated 256² signed RGB [B,3,H,W]."""
    actual, codes, frames, origins = pairs(source, start, count, torch.device("cpu"))
    result = render(model, codes, frames, origins)
    return tuple(shift_rgb(x, shifts[start : start + count]) for x in (actual, result))


@torch.no_grad()
def cache(source: str, model: nn.Module, semantic: Semantic, shifts: Tensor, batch: int) -> Tensor:
    """Offsets [N,2] to frozen, real and reconstructed paired [N,2,16,16,1536] BF16 token maps."""
    result = torch.empty(len(shifts), 2, 16, 16, 1536, dtype=torch.bfloat16)
    for start in range(0, len(shifts), batch):
        images = reconstruct(source, model, start, batch, shifts)
        for side, image in enumerate(images):
            feature = maps(semantic.patches(image))
            result[start : start + batch, side].copy_(feature.movedim(1, -1))
    return result


def predict(critic: nn.Module, features: Tensor) -> tuple[Tensor, Tensor]:
    """Features [N,2,16,16,1536] to two [N,16,16] FP32 score grids, real and reconstructed."""
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        scores = critic(features.flatten(0, 1).movedim(-1, 1)).float()
    return scores[::2, 0], scores[1::2, 0]


def penalty(real: Tensor, fake: Tensor) -> Tensor:
    """Paired [B,H,W] signed logits to balanced hinge loss."""
    return 0.5 * (functional.relu(1 - real).mean() + functional.relu(1 + fake).mean())


@torch.no_grad()
def evaluate(critic: nn.Module, features: Tensor, batch: int) -> dict:
    """Score non-overlapping pairs [N,2,16,16,1536] using the patch and crop-mean decision rules."""
    parts = [predict(critic, b) for b in features.split(batch)]
    real, fake = [torch.cat(items, 0) for items in zip(*parts, strict=True)]
    gap = real - fake
    score = gap.mean((1, 2))
    a, b = real.mean((1, 2)), fake.mean((1, 2))
    return dict(
        loss=penalty(real, fake).item(),
        center_win=(gap[:, 4:12, 4:12] > 0).float().mean().item(),
        patch_win=(gap > 0).float().mean().item(),
        pair_win=(score > 0).float().mean().item(),
        auc=(a[:, None] > b[None, :]).float().mean().item(),
        gap=score.mean().item(),
        se=score.std().item() / len(score) ** 0.5,
    )


@torch.no_grad()
def context_validation(
    source: str,
    model: nn.Module,
    semantic: Semantic,
    critic: nn.Module,
    shifts: Tensor,
    size: int,
    batch: int,
) -> dict:
    """Evaluate with the same [N,2] pixel shifts and noise, with and without artificial boundaries."""
    validation = len(shifts) - size
    features = torch.empty(2, validation, 2, 16, 16, 1536, dtype=torch.bfloat16)
    generator = torch.Generator().manual_seed(81814)
    for first in range(size, len(shifts), batch):
        truth, _, frame, _ = pairs(source, first, batch, torch.device("cpu"))
        noise = torch.randn(batch, 32, 64, 64, generator=generator) * getattr(model, "noise", 1.0)
        offsets = shifts[first : first + batch]
        rows = slice(first - size, first - size + batch)
        actual = maps(semantic.patches(shift_rgb(truth, offsets)))
        features[:, rows, 0].copy_(actual.movedim(1, -1))
        for side, margin in enumerate((0, 64)):
            reconstruction = render_region(model, frame, noise, margin)
            tokens = maps(semantic.patches(shift_rgb(reconstruction, offsets)))
            features[side, rows, 1].copy_(tokens.movedim(1, -1))
    return dict(
        crop=evaluate(critic, features[0], batch), extended=evaluate(critic, features[1], batch)
    )


def probe(number: int, size: int, validation: int, epochs: int, batch: int, rate: float) -> None:
    """Fit only the discriminator on paired crops with a frozen feature extractor and decoder."""
    if min(size, validation, epochs, batch) <= 0 or size % batch or validation % batch:
        raise ValueError((size, validation, batch))
    torch.manual_seed(55712)
    plan = load_run(PHASE / "runs" / f"run_{number:04d}.py").plan
    model = plan.build(False)
    model.load_state_dict(load_file(plan.output() / "checkpoints" / "model.safetensors"))
    model.eval().requires_grad_(False).to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    semantic = Semantic().eval()
    torch.manual_seed(8733)
    shifts = torch.randint(0, 16, (size + validation, 2)) - 8
    features = cache(plan.source, model, semantic, shifts, batch)
    torch.manual_seed(1792)
    critic = token_critic().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        critic.parameters(), lr=rate, betas=(0.5, 0.99), weight_decay=0.01
    )
    history = []
    for epoch in range(1, epochs + 1):
        for index in torch.randperm(size).split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = penalty(*predict(critic, features[index]))
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            optimizer.step()
        if epoch in {1, 3, epochs // 2, epochs}:
            held = evaluate(critic, features[size:], batch)
            train = evaluate(critic, features[:validation], batch)
            history.append(dict(epoch=epoch, train=train, test=held))
    critic.requires_grad_(False)
    del features
    gradients = []
    for start in range(size, size + validation, batch):
        _, prediction = reconstruct(plan.source, model, start, batch, shifts)
        prediction.requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            gen = -critic(maps(semantic.patches(prediction))).float().mean() * 0.01
        grad = torch.autograd.grad(gen, prediction)[0]
        if not grad.isfinite().all():
            raise ValueError("Non-finite RGB gradient")
        gradients.append(describe(grad, 16 if plan.source == "h3" else 8))
    gradient = {k: sum(r[k] for r in gradients) / len(gradients) for k in gradients[0]}
    context = context_validation(plan.source, model, semantic, critic, shifts, size, batch)
    row = dict(
        run=number,
        checkpoint="model",
        size=size,
        validation=validation,
        batch=batch,
        rate=rate,
        epochs=epochs,
        seed=8733,
        history=history,
        gradient=gradient,
        context=context,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / f"{number:04d}_{size}_{validation}_{epochs}_context.json").write_text(
        json.dumps(row, indent=2) + "\n"
    )
    print(number, context, gradient, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("numbers", type=int, nargs="+")
    parser.add_argument("--size", type=int, default=480)
    parser.add_argument("--validation", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rate", type=float, default=2.5e-5)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(10)
    for number in args.numbers:
        probe(number, args.size, args.validation, args.epochs, args.batch, args.rate)


if __name__ == "__main__":
    main()
