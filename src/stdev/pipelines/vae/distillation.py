"""Train only the joint 48-to-4 decoder from aligned frozen teacher samples."""

import math

import torch
from torch import nn
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.pipelines.vae.alpha import to_alpha
from stdev.pipelines.vae.decoder import decoder_for
from stdev.pipelines.vae.engine import Batch, Stage, rank, stream
from stdev.pipelines.vae.loss import distance_vgg
from stdev.pipelines.vae.model import digest
from stdev.pipelines.vae.pairs import SOURCES, TeacherBatches, validate
from stdev.pipelines.vae.selection import selection


def objective(
    network: nn.Module, inputs: Batch, perceptual: _LPIPS | None, gram: float
) -> torch.Tensor:
    """[B,256,256,3] RGB bytes, signed gray [B,256,256,1] and [B,32,32,48] raw FP16 codes to scalar diagnostics."""
    image = inputs[0].permute(0, 3, 1, 2).float().div(127.5).sub(1)
    target = inputs[1].permute(0, 3, 1, 2).float()
    codes = inputs[2].permute(0, 3, 1, 2).float()
    output = network(codes).float()
    rgb, gray = output[:, :3], output[:, 3:]
    pixel = (rgb - image).abs().mean()
    opacity = (gray - target).abs().mean()
    distance = (
        distance_vgg(perceptual, rgb, image, gram=gram)
        if perceptual is not None
        else torch.zeros_like(pixel)
    )
    total = pixel + 0.25 * distance + opacity
    with torch.no_grad():
        alpha = (to_alpha(gray) - to_alpha(target)).abs().mean() * 0.5
    return torch.stack((total, pixel, distance, opacity, alpha))


def joint_stage(
    pair_run: str, preset: str, step: int, batch: int, minutes: float | None, tiny: bool
) -> Stage:
    if minutes is None:
        minutes = 30 if preset == "preview" else 120
    if batch < 1 or minutes <= 0 or not math.isfinite(minutes):
        raise ValueError("Invalid joint decoder budget")
    dataset = TeacherBatches(pair_run, rank(), batch)
    plan = dataset.plan
    for name in ("rgb", "alpha"):
        if selection(plan[f"{name}_run"])["sha256"] != plan[f"{name}_sha256"]:
            raise ValueError(f"{name} changed after caching")
    if rank() == 0:
        validate(dataset.root, plan, False)
    loader = stream(dataset, step, workers=3)
    torch.manual_seed(1000)
    model = decoder_for(preset, tiny=tiny)
    perceptual = (
        None
        if tiny
        else _LPIPS(net="vgg")
        .eval()
        .requires_grad_(False)
        .to(device="cuda", memory_format=torch.channels_last)
    )
    gram = 1.2 if preset == "preview" else 0.6

    def loss(network: nn.Module, inputs: Batch) -> torch.Tensor:
        """Full teacher crops and raw codes to RGB, opacity and perceptual loss terms."""
        return objective(network, inputs, perceptual, gram)

    examples = [
        (
            torch.randint(256, (batch, 256, 256, 3), device="cuda", dtype=torch.uint8),
            torch.rand(batch, 256, 256, 1, device="cuda", dtype=torch.float16).mul(2).sub(1),
            torch.randn(batch, 32, 32, 48, device="cuda", dtype=torch.float16),
        )
    ]
    return Stage(
        model,
        loss,
        examples,
        loader,
        ("loss", "rgb_l1", "perceptual", "gray_l1", "alpha_mae", "norm"),
        SOURCES,
        3e-4,
        400,
        dict(
            stage="joint",
            preset=preset,
            tiny=tiny,
            pair_run=pair_run,
            batch=batch,
            gram=gram,
            rgb_run=plan["rgb_run"],
            alpha_run=plan["alpha_run"],
            rgb_sha256=plan["rgb_sha256"],
            alpha_sha256=plan["alpha_sha256"],
            manifest_sha256=digest(dataset.root / "manifest.json"),
            training_budget=60.0 * minutes,
            smoke_pairs=plan["smoke"],
        ),
        score_key="joint_score",
    )
