"""Test whether decoder training can suppress periodic errors without changing the encoder or DiT."""

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import write_json
from decoder_inputs import (
    BATCH,
    DESTINATION,
    N_TEST,
    SAMPLES,
    SCHEDULE,
    model_for,
    source,
    weights_digest,
)
from edges import measure
from metrics import boundary
from scratch_alignment import source as implementation
from seams import gradient_profile, phase_profile, summarize

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "decoder_pilot"
MODES = ("clean", "jitter", "sensitivity", "uniform", "excess")
TRANSFER = ("baseline", "relative", "texture", "texture_relative")
SIGMA = 0.15


def strengths(delta: torch.Tensor) -> torch.Tensor:
    """RMS in [-2,2] RGB changes [B,3,128,128] at each phase, [2 directions,2 pooling lengths,8]."""
    output = []
    for field in (delta, delta.transpose(2, 3)):
        edges = field[:, :, 8:120, 8:120] - field[:, :, 8:120, 7:119]
        blocks = edges.reshape(len(field), 3, 14, 8, 14, 8)
        point = blocks.square().mean((0, 1, 2, 3, 4))
        line = blocks.mean(3).square().mean((0, 1, 2, 3))
        output.append(torch.stack([point, line]))
    return (torch.stack(output) + 1e-10).sqrt()


def relative_penalty(delta: torch.Tensor) -> torch.Tensor:
    """Compare gradient RMS by phase on [4,3,128,128] decoded changes, removing the global scale derivative."""
    values = strengths(delta)
    target = values.mean(-1, keepdim=True)
    return (torch.relu(values / target - 1).square() * target.detach()).mean()


def penalty(delta: torch.Tensor, mode: str) -> torch.Tensor:
    """For [B,3,128,128] decoder changes in training units, compare single-pixel and 8-pixel gradients."""
    pattern = strengths(delta)
    target = pattern.mean(-1, keepdim=True).detach()
    error = pattern - target
    if mode == "excess":
        error = torch.relu(error)
    return (error.square() / target).mean()


def losses(
    model: torch.nn.Module,
    batch: tuple[torch.Tensor, ...],
    vgg: torch.nn.Module,
    objective: Callable[[torch.nn.Module, torch.Tensor, torch.Tensor], torch.Tensor],
    mode: str,
) -> dict[str, torch.Tensor]:
    """RGB target [4,3,128,128] on [-1,1], sampled codes and perturbation [4,32,16,16] to losses."""
    image, latent, noise = batch
    decoded = model.reconstruct(latent)
    base = (decoded - image).abs().mean() + 0.25 * objective(vgg, decoded, image)
    values = dict(clean=base)
    if mode == "clean":
        return values
    changed = model.reconstruct(latent + noise)
    delta = changed - decoded
    if mode == "relative":
        values["relative"] = relative_penalty(delta)
    if mode in ("jitter", "calibrate"):
        values["jitter"] = (changed - image).abs().mean()
    if mode in ("sensitivity", "calibrate"):
        values["sensitivity"] = delta.square().mean().sqrt()
    for name in ("uniform", "excess"):
        if mode in (name, "calibrate"):
            values[name] = penalty(delta, name)
    return values


def inputs(data: dict, images: torch.Tensor, seed: int) -> tuple[torch.Tensor, ...]:
    """Permute [2048,3,128,128] training images on [-1,1] and create paired [2048,32,16,16] samples and errors."""
    stream = torch.Generator().manual_seed(seed)
    rows = torch.randperm(SCHEDULE * BATCH, generator=stream)
    means = data["means"][rows]
    latent = means + (0.5 * data["logvars"][rows]).exp() * torch.randn(
        means.shape, generator=stream
    )
    noise = SIGMA * data["scale"] * torch.randn(means.shape, generator=stream)
    return tuple(
        x.contiguous(memory_format=torch.channels_last) for x in (images[rows], latent, noise)
    )


def calibrate(
    model: torch.nn.Module,
    examples: tuple[torch.Tensor, ...],
    vgg: torch.nn.Module,
    objective: Callable[[torch.nn.Module, torch.Tensor, torch.Tensor], torch.Tensor],
) -> dict:
    """Set each optional loss to 20% of the decoder gradient norm on fixed paired pilot batches."""
    ratios = []
    for index in range(4):
        batch = tuple(x[index * BATCH : (index + 1) * BATCH] for x in examples)
        parts = losses(model, batch, vgg, objective, "calibrate")
        norms = {}
        for key, value in parts.items():
            gradients = torch.autograd.grad(
                value, tuple(model.decoder.parameters()), retain_graph=True
            )
            norms[key] = torch.stack([p.square().sum() for p in gradients]).sum().sqrt().item()
        assert all(np.isfinite(v) and v > 0 for v in norms.values())
        ratios.append({key: v / norms["clean"] for key, v in norms.items()})
    return dict(
        observed=ratios,
        weights={key: 0.2 / float(np.median([r[key] for r in ratios])) for key in MODES[1:]},
    )


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    data: dict,
    images: torch.Tensor,
    vgg: torch.nn.Module,
    objective: Callable[[torch.nn.Module, torch.Tensor, torch.Tensor], torch.Tensor],
    native: tuple[str, str, int] | None = None,
) -> dict:
    """Measure 192 held-out crops [N,3,128,128] and 640 paired generated [N,32,16,16] raw codes on CPU."""
    means = data["means"][-N_TEST:]
    target = images[-N_TEST:]

    def decode(codes: torch.Tensor) -> torch.Tensor:
        """Raw [N,32,16,16] to centered [N,3,128,128] RGB before clipping."""
        return torch.cat([model.reconstruct(batch) for batch in codes.split(8)])

    clean = decode(means)
    error = (clean.clamp(-1, 1) - target) * 0.5
    psnr = -10 * error.square().mean((1, 2, 3)).log10()
    distances = [
        objective(vgg, a, b).item() for a, b in zip(clean.split(8), target.split(8), strict=True)
    ]
    generated = decode(data["generated"]).clamp(-1, 1)
    rgb = generated.add(1).mul(127.5).round().byte().permute(0, 2, 3, 1)
    assert len(rgb) == SAMPLES
    stats = dict(
        psnr=float(psnr.mean()),
        per_image=psnr.tolist(),
        perceptual=float(np.mean(distances)),
        generated=boundary(rgb),
        jumps=measure(rgb.numpy()),
    )
    noise = torch.randn(means.shape, generator=torch.Generator().manual_seed(920)) * data["scale"]
    for pct in (5, 10, 20):
        disturbed = decode(means + noise * (pct / 100))
        change = (disturbed.clamp(-1, 1) - clean.clamp(-1, 1)) * 0.5
        profile = summarize(gradient_profile(change, 8), phase_profile(change, 8))
        profile.pop("per_image_energy")
        pattern = strengths(change)
        profile.update(
            response_db=float((-10 * change.square().mean((1, 2, 3)).log10()).mean()),
            line_ratio=float(
                (pattern[:, 1, 0].square().mean() / pattern[:, 1, 4].square().mean()).sqrt()
            ),
        )
        stats[f"noise_{pct}"] = profile
    if native is not None:
        from decoder_transfer import measure_native

        stats["native"] = measure_native(model, data["scale"], *native, rgb)
    return stats


def experiment(name: str, mode: str, seed: int, smoke: bool, native: bool) -> None:
    start = time.monotonic()
    assert not torch.cuda.is_available()
    images, fingerprint = source()
    data = torch.load(DESTINATION / f"{name}.pt", weights_only=True, map_location="cpu", mmap=True)
    assert data["images"] == fingerprint and data["weights"] == weights_digest(name)
    model = model_for(name, "cpu")
    model.encoder.requires_grad_(False)
    original_objective = implementation(name).distance_vgg
    objective = (
        implementation("0115").distance_vgg
        if mode in ("texture", "texture_relative")
        else original_objective
    )
    vgg = _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    folder = OUTPUT / name
    basis = dict(
        weights=data["weights"],
        denoiser=data["denoiser"],
        photos=fingerprint,
        model=name,
        sigma=SIGMA,
    )
    prepared = inputs(data, images, seed + 551)
    if mode == "calibrate":
        assert seed == 0
        record = calibrate(model, prepared, vgg, objective)
        print(name, record, flush=True)
        if smoke:
            return
        stats = evaluate(model, data, images, vgg, objective)
        write_json(folder / "calibration.json", dict(**basis, calibration=record, reference=stats))
        print("Original", name, compact(stats), flush=True)
        return
    control = json.loads((folder / "calibration.json").read_text())
    assert all(control[key] == value for key, value in basis.items())
    regularizer = "excess" if mode == "half" else mode
    weight = control["calibration"]["weights"].get(regularizer, 0.0)
    if mode == "half":
        weight *= 0.5
    if mode in TRANSFER:
        assert name == "0130" and not native
        regularizer = "relative" if "relative" in mode else "clean"
        weight = (
            control["calibration"]["weights"]["excess"] * 0.5 if regularizer == "relative" else 0.0
        )
    optimizer = torch.optim.AdamW(
        model.decoder.parameters(), lr=0, betas=(0.9, 0.99), weight_decay=0.01, fused=True
    )
    for step in range(2 if smoke else SCHEDULE):
        span = slice(step * BATCH, (step + 1) * BATCH)
        batch = tuple(x[span] for x in prepared)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = 3e-5 * min(
            1.0, (step + 1) / 40, max(0.01, 2 * (1 - step / SCHEDULE))
        )
        values = losses(model, batch, vgg, objective, regularizer)
        loss = values["clean"] + weight * values[regularizer]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step == 0:
            assert all(p.grad is None for p in model.encoder.parameters())
            assert all(
                p.grad is not None and p.grad.isfinite().all() for p in model.decoder.parameters()
            )
    if smoke:
        return
    stats = evaluate(
        model, data, images, vgg, original_objective, (name, mode, seed) if native else None
    )
    if mode in TRANSFER:
        path = DESTINATION / f"stage_{name}_{mode}_{seed}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(model.state_dict(), temporary)
        with temporary.open("rb") as stream:
            basis["checkpoint"] = hashlib.file_digest(stream, "sha256").hexdigest()
        temporary.replace(path)
        basis["training_gram"] = 2.4 if mode.startswith("texture") else 0.6
        if mode == "baseline":
            reference = json.loads((folder / f"clean_{seed}.json").read_text())
            assert abs(float(reference["stats"]["psnr"]) - stats["psnr"]) < 0.005
    digests = [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in prepared]
    write_json(
        folder / f"{mode}_{seed}.json",
        dict(
            **basis,
            mode=mode,
            seed=seed,
            weight=weight,
            stats=stats,
            draws=digests,
            seconds=time.monotonic() - start,
        ),
    )
    print(mode, compact(stats), round(time.monotonic() - start, 1), flush=True)


def compact(stats: dict) -> list[float]:
    noise = stats["noise_10"]
    return [
        round(x, 5)
        for x in (
            stats["psnr"],
            stats["perceptual"],
            noise["response_db"],
            noise["ratio"],
            noise["max_min"],
            noise["line_ratio"],
            stats["generated"]["boundary_vs_midpoint"],
            100 * stats["jumps"]["excess"],
            100 * stats["jumps"]["se"],
        )
    ]


def report(name: str, modes: list[str], seed: int) -> None:
    directory = OUTPUT / name
    original = json.loads((directory / "calibration.json").read_text())["reference"]
    print("model mode PSNR perceptual response G10 spread line midpoint jump_pp SE")
    print(name, "original", *compact(original))
    draws = None
    for mode in modes:
        result = json.loads((directory / f"{mode}_{seed}.json").read_text())
        if draws is None:
            draws = result["draws"]
        assert draws == result["draws"]
        print(name, mode, *compact(result["stats"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("modes", nargs="+", choices=("calibrate", "half", *MODES, *TRANSFER))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        report(args.name, args.modes, args.seed)
    else:
        for mode in args.modes:
            experiment(args.name, mode, args.seed, args.smoke, args.native)
