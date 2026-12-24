"""Compare absolute and paired discriminator training on frozen Taiga reconstructions."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crop_probe import render_region
from gradient_probe import describe, pairs
from jitter_v1 import shift_rgb
from noise_response import load
from paired_head_v1 import criterion
from teaching_v1 import Semantic
from token_probe import evaluate, maps, predict, token_critic

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/critics"


@torch.no_grad()
def cache(
    model: nn.Module, semantic: Semantic, shifts: Tensor, size: int, batch: int
) -> tuple[Tensor, Tensor, Tensor]:
    """[N,2] shifts to paired [N,2,16,16,1536] maps and held-out signed [K,3,256,256] crops."""
    features = torch.empty(len(shifts), 2, 16, 16, 1536, dtype=torch.bfloat16)
    held = torch.empty(len(shifts) - size, 2, 3, 256, 256)
    extended = torch.empty_like(features[size:])
    rng = torch.Generator().manual_seed(1183)
    for start in range(0, len(shifts), batch):
        truth, _, frame, _ = pairs(model.source, start, batch, torch.device("cpu"))
        noise = torch.randn(batch, 32, 64, 64, generator=rng) * model.noise
        index = slice(start, start + batch)
        for side, rgb in enumerate((truth, render_region(model, frame, noise, 0))):
            angular = maps(semantic.patches(shift_rgb(rgb, shifts[index])))
            features[index, side].copy_(angular.movedim(1, -1))
        if start >= size:
            target = slice(start - size, start - size + batch)
            result = render_region(model, frame, noise, 64)
            for side, rgb in enumerate((truth, result)):
                values = shift_rgb(rgb, shifts[index])
                held[target, side] = values
                angular = maps(semantic.patches(values))
                extended[target, side].copy_(angular.movedim(1, -1))
    return features, extended, held


def fit(
    features: Tensor, size: int, ranking: float, batch: int, epochs: int
) -> tuple[nn.Module, list[dict]]:
    """Train a discriminator on the first 'size' of [N,2,16,16,1536] paired token maps."""
    torch.manual_seed(1792)
    critic = token_critic().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        critic.parameters(), lr=2.5e-5, betas=(0.5, 0.99), weight_decay=0.01
    )
    history = []
    for epoch in range(1, epochs + 1):
        for index in torch.randperm(size).split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(*predict(critic, features[index]), ranking)
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            optimizer.step()
        if epoch in {1, epochs // 2, epochs}:
            history.append(
                dict(
                    epoch=epoch,
                    held=evaluate(critic, features[size:], batch),
                    train=evaluate(critic, features[: len(features) - size], batch),
                )
            )
    return critic.eval().requires_grad_(False), history


def gradients(
    semantic: Semantic, critics: dict[str, nn.Module], held: Tensor, batch: int, period: int
) -> dict:
    """Evaluate signed RGB derivatives on [N,2,3,256,256] real and reconstructed crops."""
    records = {name: [] for name in critics}
    for data in held.split(batch):
        image = data[:, 0]
        prediction = data[:, 1].detach().requires_grad_(True)
        residual = prediction.detach() - image
        features = maps(semantic.patches(prediction))
        anchor = None
        for name, critic in critics.items():
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                gen = -critic(features).float().mean() * 0.0035
            gradient = torch.autograd.grad(gen, prediction, retain_graph=True)[0]
            if not gradient.isfinite().all():
                raise FloatingPointError(name)
            if anchor is None:
                anchor = gradient
            metrics = describe(gradient, period)
            metrics.update(
                control=functional.cosine_similarity(
                    anchor.flatten(1).double(), gradient.flatten(1).double()
                )
                .mean()
                .item(),
                paired=functional.cosine_similarity(
                    residual.flatten(1).double(), gradient.flatten(1).double()
                )
                .mean()
                .item(),
                norm=gradient.norm().item(),
            )
            records[name].append(metrics)
    return {
        name: {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
        for name, rows in records.items()
    }


def run(number: int, size: int, check: int, batch: int, epochs: int) -> None:
    if (
        min(size, check, batch, epochs) < 1
        or check > size
        or size % batch
        or check % batch
        or size + check > 629
    ):
        raise ValueError((size, check, batch, epochs))
    path = OUTPUT / f"run_{number:04d}_{size}_{check}_{batch}_{epochs}.json"
    if path.exists():
        raise FileExistsError(path)
    torch.manual_seed(55712)
    model = load(number, "model")
    semantic = Semantic().eval()
    shifts = (
        torch.randint(0, 16, (size + check, 2), generator=torch.Generator().manual_seed(8733)) - 8
    )
    features, extended, held = cache(model, semantic, shifts, size, batch)
    critics = {}
    rows = {}
    for name, ranking in [("hinge", 0.0), ("half", 0.5), ("paired", 1.0)]:
        critics[name], history = fit(features, size, ranking, batch, epochs)
        test = evaluate(critics[name], extended, batch)
        real, fake = predict(critics[name], extended)
        stats = dict(
            spread=float(torch.cat([real, fake]).std()),
            center=float(torch.cat([real, fake]).mean()),
        )
        rows[name] = dict(ranking=ranking, history=history, extended=test, **stats)
        print(number, name, "extended", test, stats, flush=True)
    derivative = gradients(semantic, critics, held, batch, 16 if model.source == "h3" else 8)
    print(number, "gradients", derivative, flush=True)
    for name, table in derivative.items():
        rows[name]["gradient"] = table
    record = dict(number=number, size=size, check=check, batch=batch, epochs=epochs, results=rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--check", type=int, default=96)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.number, args.size, args.check, args.batch, args.epochs)
