"""Measure gradient scales for spatial consistency and teacher posterior losses on 4KLSDB."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, MODELS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import load_images, model_for


def spatial_terms(mean: torch.Tensor, translated: torch.Tensor) -> dict[str, torch.Tensor]:
    """Two corresponding [B,32,32,32] raw means, second shifted right one pixel, to scalar losses."""
    variance = mean.var(dim=(0, 2, 3), correction=0, keepdim=True).clamp_min(1e-4)
    center = mean[:, :, 4:-4, 4:-4]
    right = mean[:, :, 4:-4, 5:-3]
    below = mean[:, :, 5:-3, 4:-4]
    shifted = translated[:, :, 4:-4, 4:-4]
    consistency = ((center - shifted).square() / variance).mean()
    fractional = ((torch.lerp(center, right, 0.125) - shifted).square() / variance).mean()
    neighbors = 0.25 * (((center - right).square() + (center - below).square()) / variance).mean()
    return dict(shift=consistency, fractional=fractional, neighbors=neighbors)


def teacher_terms(
    mean: torch.Tensor, log_variance: torch.Tensor, teacher: torch.Tensor
) -> dict[str, torch.Tensor]:
    """[B,32,32,32] mean and log variance and [B,64,32,32] reference posterior to scalar losses."""
    target, reference = teacher.chunk(2, dim=1)
    reference = reference.clamp(-5, 2)
    difference = (mean - target).square()
    log_ratio = log_variance - reference
    scale_kl = 0.5 * (log_ratio.exp() - 1 - log_ratio).mean()
    discrepancy = 0.5 * (difference * (-reference).exp()).mean()
    scale_mse = ((log_variance * 0.5).exp() - (reference * 0.5).exp()).square().mean()
    return dict(
        anchor=difference.mean(), scale_kl=scale_kl, location_kl=discrepancy, scale_mse=scale_mse
    )


def main() -> None:
    torch.manual_seed(195)
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0074.py")
    implementation = sys.modules[type(run).__module__]
    reference = (
        AutoencoderKLFlux2.from_pretrained(
            MODELS_DIRECTORY / "FLUX.2-small-decoder", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        .to(memory_format=torch.channels_last)
    )
    del reference.decoder
    loss = _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    crops = load_images("4klsdb", 14, 258)[1:-1] * 2 - 1
    output = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "gradients"
    output.mkdir(exist_ok=True, parents=True)
    for name in ("initial", "0074", "0075"):
        model = (
            implementation.LocalFlux(pretrained=True)
            if name == "initial"
            else model_for(name, "cpu")
        )
        model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
        model.quant_conv.requires_grad_(True)
        generator = torch.Generator().manual_seed(19)
        groups = []
        for crop in crops.split(4):
            image = crop[:, :, :256, :256].contiguous(memory_format=torch.channels_last)
            shifted = crop[:, :, :256, 1:257].contiguous(memory_format=torch.channels_last)
            anchor = reference.quant_conv(reference.encoder(image))
            mean, log_variance = model.posterior(image)
            other = model.posterior(shifted)[0]
            z = mean + torch.randn(mean.shape, generator=generator) * (0.5 * log_variance).exp()
            result = model.reconstruct(z)
            pixel = (result - image).abs().mean()
            reconstruction = pixel + 0.25 * implementation.distance_vgg(loss, result, image)
            losses = dict(
                reconstruction=reconstruction,
                **spatial_terms(mean, other),
                **teacher_terms(mean, log_variance, anchor),
            )
            row = {}
            for key, metric in losses.items():
                gradient = torch.autograd.grad(
                    metric, model.quant_conv.weight, retain_graph=key != "scale_mse"
                )[0]
                location, scale = gradient.chunk(2, dim=0)
                row[key] = dict(
                    value=float(metric.detach()),
                    location=float(location.norm()),
                    scale=float(scale.norm()),
                    total=float(gradient.norm()),
                )
            groups.append(row)
        summary = {}
        for key in groups[0]:
            section = "scale" if key in {"scale_mse", "scale_kl"} else "location"
            ratios = [g["reconstruction"][section] / g[key][section] for g in groups]
            summary[key] = dict(
                mean_loss=float(np.mean([g[key]["value"] for g in groups])),
                matched_weight=float(np.median(ratios)),
                section=section,
            )
        print(
            name,
            [
                (k, round(v["mean_loss"], 5), round(v["matched_weight"], 5))
                for k, v in summary.items()
            ],
            flush=True,
        )
        (output / f"shift_{name}.json").write_text(
            json.dumps(dict(batches=groups, summary=summary), indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
