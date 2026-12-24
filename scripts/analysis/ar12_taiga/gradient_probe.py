"""Compare objective derivatives on fixed reconstructions from the screened training pool."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, MODELS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.vae.loss import distance_vgg

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE.name / "gradients"
sys.path.insert(0, str(PHASE))
from distribution_v1 import groups
from jitter_v1 import phase_error, shift_rgb
from moments_v1 import Moments
from photos import RGB, TAIGA
from teaching_v1 import Semantic, render
from texture_v1 import Objective


def pairs(
    source: str, start: int, size: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Training examples to a [B,3,256,256] signed crop, local and full NCHW means, [B,2] origins."""
    entries = json.loads((TAIGA / "index.json").read_text())[start : start + size]
    if len(entries) != size or {i for i, _ in entries} != {0}:
        raise ValueError("Select a slice from the first training shard")
    stride = 16 if source == "h3" else 8
    indices = [i for _, i in entries]
    frames = np.load(TAIGA / f"{source}_000.npy", mmap_mode="r")
    truths = np.load(RGB / "000.npy", mmap_mode="r")
    codes = torch.from_numpy(frames[indices]).to(
        device=device, dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    crop = codes[:, :, 384 // stride : 640 // stride, 384 // stride : 640 // stride].contiguous(
        memory_format=torch.channels_last
    )
    image = (
        torch.from_numpy(truths[indices, 384:640, 384:640]).to(device).permute(0, 3, 1, 2).float()
        / 127.5
        - 1
    )
    origins = torch.full((size, 2), 384, device=device)
    return image, crop, codes, origins


def describe(gradient: Tensor, period: int) -> dict:
    """Signed-output derivatives [B,3,256,256] to L2 norms and relative energy in aligned patterns."""
    phase = gradient.unflatten(-2, (-1, period)).unflatten(-1, (-1, period)).mean((0, 2, 4))
    phase = phase - phase.mean((1, 2), keepdim=True)
    strength = gradient.square().mean().sqrt()
    smooth = functional.avg_pool2d(gradient, 3, 1, 1, count_include_pad=False)
    return dict(
        rms_times_count=float(strength * gradient.numel()),
        periodic_fraction=float(phase.square().mean().sqrt() / strength),
        highpass_fraction=float((gradient - smooth).square().mean().sqrt() / strength),
    )


def objective_grads(terms: dict[str, Tensor], prediction: Tensor, period: int) -> dict:
    """Scalar losses and signed [B,3,H,W] prediction to metrics of per-component derivatives."""
    results = {}
    gradients = {}
    for name, loss in terms.items():
        gradient = torch.autograd.grad(loss, prediction, retain_graph=True)[0]
        if not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
            raise FloatingPointError(name)
        gradients[name] = gradient.flatten().double()
        results[name] = dict(value=loss.item(), **describe(gradient, period))
    for name, gradient in gradients.items():
        results[name]["cosine"] = {
            other: float(functional.cosine_similarity(gradient, value, dim=0))
            for other, value in gradients.items()
        }
    return results


def probe(
    number: int,
    device: torch.device,
    width: int,
    jitter: int,
    warmup: int,
    samples: int,
    batch: int,
) -> Path:
    """Use warmed DINOv2 moments and the original VGG weights. Exclude learned training critics."""
    from safetensors.torch import load_file

    torch.manual_seed(7158)
    generator = torch.Generator().manual_seed(1295)
    run = load_run(PHASE / "runs" / f"run_{number:04d}.py")
    plan = run.plan
    period = 16 if plan.source == "h3" else 8
    model = plan.build(False)
    model.load_state_dict(load_file(plan.output() / "checkpoints" / "model.safetensors"))
    model.eval().requires_grad_(False).to(
        device=device, dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    semantic = Semantic().to(device)
    moments = Moments(4 * 384 // width, width).to(device)
    moments.active.fill_(1)
    perceptual = Objective({}, 0.6).perceptual.to(device=device, memory_format=torch.channels_last)
    raw = []
    for start in range(0, warmup + samples, batch):
        image, codes, frame, origins = pairs(plan.source, start, batch, device)
        with torch.no_grad():
            pixels = render(model, codes, frame, origins)
        pixels.requires_grad_(start >= warmup)
        offsets = (
            torch.randint(max(1, jitter), (batch, 2), generator=generator).to(device) - jitter // 2
        )
        prediction = shift_rgb(pixels, offsets)
        target = shift_rgb(image, offsets)
        a, b = semantic.patches(prediction), semantic.patches(target)
        x, y = [torch.cat([groups(part, width) for part in values]) for values in (a, b)]
        displacement = (moments(x, y) + 1e-5).sqrt()
        if start < warmup:
            continue
        cosine = torch.stack([1 - (p * q).sum(-1).mean() for p, q in zip(a, b, strict=True)]).mean()
        perceptual_error = distance_vgg(perceptual, prediction, target, gram=0.6)
        terms = {
            "pixel": (pixels - image).abs().mean(),
            "vgg": perceptual_error * 0.25,
            "moments": displacement * 0.2,
            "cosine": cosine * 0.2,
            "phase": phase_error(pixels, image, period) * 0.25,
        }
        raw.append(objective_grads(terms, pixels, period))
        del a, b, x, y, displacement, cosine, terms, prediction, pixels, perceptual_error
    summary = {}
    for label in raw[0]:
        summary[label] = {
            key: float(np.mean([item[label][key] for item in raw]))
            for key in raw[0][label]
            if key != "cosine"
        }
        summary[label]["cosine"] = {
            key: float(np.mean([item[label]["cosine"][key] for item in raw])) for key in raw[0]
        }
        s = summary[label]
        print(
            number,
            label,
            *(
                round(s[key], 4)
                for key in ("value", "rms_times_count", "periodic_fraction", "highpass_fraction")
            ),
            round(s["cosine"]["vgg"], 4),
            flush=True,
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = (
        OUTPUT
        / f"{plan.name}_jitter{jitter}_d{width}_{warmup}_{samples}_b{batch}_{device.type}.json"
    )
    path.write_text(
        json.dumps(
            dict(
                run=plan.name,
                device=str(device),
                width=width,
                jitter=jitter,
                warmup=warmup,
                samples=samples,
                batch=batch,
                summary=summary,
                raw=raw,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--jitter", type=int, nargs="+", default=[16])
    parser.add_argument("--width", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--warmup", type=int, default=96)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=10)
    args = parser.parse_args()
    if args.batch < 1 or args.warmup % args.batch or args.samples % args.batch or args.samples <= 0:
        parser.error("Use complete batches")
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    torch.set_num_threads(args.threads)
    print(
        "Run, weighted term, value, RMS × size, periodic fraction, high-pass fraction, cosine to VGG",
        flush=True,
    )
    for number in args.runs:
        for jitter in args.jitter:
            print(
                probe(
                    number,
                    torch.device(args.device),
                    args.width,
                    jitter,
                    args.warmup,
                    args.samples,
                    args.batch,
                )
            )


if __name__ == "__main__":
    main()
