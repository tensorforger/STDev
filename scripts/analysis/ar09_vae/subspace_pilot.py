"""Screen optional teacher losses during the first 1,024 CPU updates of the 18.44M WiT."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    RESEARCH_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
from latent_curve import TRAIN, VALIDATION, classify, pooled, sample
from noise import model_for
from teacher_subspace import DESTINATION, EVALUATION, write_json

RUN = RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0127.py"
INPUTS = DEV_DIRECTORY / "ar09_vae" / "subspace_pilot.pt"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "subspace_pilot"
STEPS = 1024
BATCH = 4
N_TEST = 192
MODES = ("none", "raw", "first16", "last16", "weak16", "last24", "random16", "white")


@torch.inference_mode()
def prepare() -> None:
    """Cache matched training pairs once on CPU and reserve new photos for diagnostic readouts."""
    run = load_run(RUN)
    config = sys.modules[type(run).__module__]
    reserved = torch.load(EVALUATION, weights_only=True, map_location="cpu")["rows"]
    shards = [
        np.load(file, mmap_mode="r")
        for file in sorted((TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k").glob("*.npy"))
    ]
    generator = np.random.default_rng(128285)
    available = np.setdiff1d(np.arange(49691), [*config.EXCLUDED_ROWS, *reserved])
    indices = generator.choice(available, BATCH * STEPS + N_TEST, replace=False)
    starts = generator.integers(0, 1024 - 128 + 1, (len(indices), 2))
    crops = [
        shards[index // 629][index % 629, y : y + 128, x : x + 128]
        for index, (y, x) in zip(indices, starts, strict=True)
    ]
    rgb = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
    model = model_for("kvae", "cpu").model.eval().to(memory_format=torch.channels_last)
    del model.decoder
    examples = torch.cat((rgb[:-N_TEST:BATCH], rgb[-N_TEST:]))
    means = torch.cat(
        [model.encode(x.contiguous(memory_format=torch.channels_last)) for x in examples.split(8)]
    )
    assert means.shape == (STEPS + N_TEST, 32, 16, 16)
    calibration = torch.load(DESTINATION, weights_only=True, map_location="cpu")
    white = (means.movedim(1, -1) - calibration["center"]) @ calibration["pixels"]
    assert torch.isfinite(white).all()
    payload = dict(
        indices=indices.tolist(),
        images=rgb,
        raw=means,
        white=white.movedim(-1, 1),
        signature=hashlib.sha256(
            indices.tobytes() + starts.tobytes() + white.numpy().tobytes()
        ).hexdigest(),
    )
    temporary = INPUTS.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(INPUTS)
    print(INPUTS, payload["signature"], flush=True)


def target(mode: str, cache: dict) -> tuple[torch.Tensor, float]:
    """Select supervised posterior channels and a scalar weight for [1024,K,16,16] targets."""
    raw, white = cache["raw"][:STEPS], cache["white"][:STEPS]
    if mode in ("none", "raw"):
        return raw, 0.0 if mode == "none" else 0.10
    if mode == "white":
        return white, 0.10
    if mode == "first16":
        return white[:, :16], 0.10
    if mode == "random16":
        generator = torch.Generator().manual_seed(12154)
        rotation = torch.linalg.qr(torch.randn(32, 32, generator=generator, dtype=torch.float64))[0]
        return (white.movedim(1, -1) @ rotation[:, :16].float()).movedim(-1, 1), 0.10
    if mode == "last24":
        return white[:, -24:], 0.10
    assert mode in ("last16", "weak16")
    return white[:, -16:], 0.05 if mode == "weak16" else 0.10


@torch.inference_mode()
def evaluate(model: torch.nn.Module, images: torch.Tensor, reference: torch.Tensor) -> dict:
    """Score reserved RGB [192,3,128,128] on [-1,1] and predict KVAE codes [192,32,16,16]."""
    pairs = []
    for batch in images.split(8):
        mean = model.posterior(batch)[0]
        result = model.reconstruct(mean).clamp(-1, 1)
        pairs.append((mean, ((result - batch) * 0.5).square().mean((1, 2, 3))))
    codes, error = (torch.cat(items) for items in zip(*pairs, strict=True))
    x = codes.movedim(1, -1).reshape(2, -1, 32).double()
    y = reference.movedim(1, -1).reshape(2, -1, 32).double()
    x -= x[0].mean(0)
    y -= y[0].mean(0)
    normal = x[0].T @ x[0]
    ridge = torch.eye(32, dtype=torch.float64) * (normal.diag().mean() * 1e-4)
    mapping = torch.linalg.solve(normal + ridge, x[0].T @ y[0])
    residual = y[1] - x[1] @ mapping
    reference_power = y[1].square().sum(0).reshape(2, 16).sum(1)
    fraction = 1 - residual.square().sum(0).reshape(2, 16).sum(1) / reference_power
    return dict(
        psnr=float((-10 * error.log10()).mean()), first=float(fraction[0]), last=float(fraction[1])
    )


@torch.inference_mode()
def class_accuracy(model: torch.nn.Module) -> float:
    """Score the same balanced class split as latent_curve at the end of the pilot."""
    a, left, _ = sample(TRAIN, 128)
    b, right, _ = sample(VALIDATION, 96)
    labels = torch.cat([left, right])
    codes = [
        pooled(model.posterior(batch.contiguous(memory_format=torch.channels_last))[0])
        for batch in torch.cat([a, b]).split(8)
    ]
    return classify(torch.cat(codes), labels, len(a))["accuracy"]


def experiment(mode: str, seed: int, spatial: float | None = None, smoke: bool = False) -> None:
    if spatial is not None:
        from spatial_loss import OUTPUT as destination
        from spatial_loss import diagnostic, objective
    start = time.monotonic()
    cache = torch.load(INPUTS, map_location="cpu", weights_only=True, mmap=True)
    images = cache["images"].contiguous(memory_format=torch.channels_last)
    targets, weight = target(mode, cache)
    run = load_run(RUN)
    config = sys.modules[type(run).__module__]
    config.SEED = seed
    torch.manual_seed(config.SEED)
    network = run.build().to(memory_format=torch.channels_last)
    perceptual = (
        _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    )
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=0, betas=(0.9, 0.99), weight_decay=0.01, fused=True
    )
    generator = torch.Generator().manual_seed(config.SEED + 3000)
    trajectory = []
    for step in range((2 if smoke else STEPS) + 1):
        if not smoke and step in (0, 128, 400, 768, STEPS):
            point = evaluate(network, images[-N_TEST:], cache["white"][-N_TEST:])
            if step == STEPS:
                point["accuracy"] = class_accuracy(network)
            if spatial is not None:
                point.update(diagnostic(network, images[-N_TEST:]))
            point.update(step=step, elapsed=time.monotonic() - start)
            trajectory.append(point)
            print(mode, step, {k: round(v, 5) for k, v in point.items()}, flush=True)
        if step == (2 if smoke else STEPS):
            break
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = config.LEARNING_RATE * min(
            1.0, ((step // 8 + 1) * 8) / 400
        )
        batch = images[step * BATCH : step * BATCH + BATCH]
        mean, logvar = network.posterior(batch)
        eps = torch.randn(mean.shape, generator=generator)
        decoded = network.reconstruct(mean + eps * (0.5 * logvar).exp())
        kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean()
        distance = config.distance_vgg(perceptual, decoded, batch)
        alignment = (mean[0, : targets.shape[1]] - targets[step]).square().mean()
        loss = (
            (decoded - batch).abs().mean()
            + config.PERCEPTUAL_WEIGHT * distance
            + config.KL_WEIGHT * kl
            + weight * alignment
        )
        if spatial:
            loss = loss + spatial * objective(mean)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1, error_if_nonfinite=True)
        if step == 0:
            assert all(
                p.grad is not None and p.grad.abs().max().item() > 0 for p in network.parameters()
            )
        optimizer.step()
    if smoke:
        return
    if spatial is not None:
        write_json(
            destination / f"seed_{seed}" / f"{mode}_{spatial:g}.json",
            dict(
                mode=mode,
                seed=seed,
                weight=weight,
                spatial=spatial,
                samples=cache["signature"],
                points=trajectory,
            ),
        )
        return
    write_json(
        (OUTPUT / f"seed_{seed}" if seed else OUTPUT) / f"{mode}.json",
        dict(mode=mode, seed=seed, weight=weight, samples=cache["signature"], points=trajectory),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", *MODES))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    else:
        experiment(args.mode, args.seed)


if __name__ == "__main__":
    main()
