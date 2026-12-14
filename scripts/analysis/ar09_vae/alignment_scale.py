"""Estimate fixed alignment weights from CPU gradient norms on 4KLSDB crops."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2
from torch.nn import functional
from torchmetrics.functional.image.lpips import _LPIPS
from transformers import Dinov2Model

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, MODELS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import load_images, model_for


def spatial(z: torch.Tensor) -> torch.Tensor:
    """[B,N,C] features to [B,N,N] pairwise spatial cosine similarities."""
    unit = functional.normalize(z, dim=-1)
    return unit @ unit.transpose(1, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0044.py")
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
    dino = (
        Dinov2Model.from_pretrained(MODELS_DIRECTORY / "dinov2-small", local_files_only=True)
        .eval()
        .requires_grad_(False)
    )
    loss = _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    center = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    scale = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    output = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "gradients"
    output.mkdir(exist_ok=True, parents=True)
    inputs = load_images("4klsdb", 10, 256)[1:-1]
    crops = []
    with torch.no_grad():
        for rgb in inputs.split(1):
            image = 2 * rgb - 1
            latent = reference.quant_conv(reference.encoder(image)).chunk(2, dim=1)[0].float()
            normalized = (
                functional.interpolate(rgb, size=224, mode="bilinear", align_corners=False) - center
            ) / scale
            target = dino(normalized).last_hidden_state[:, 1:]
            crops.append((image, latent, spatial(target)))
    for name in args.models:
        if name == "initial8":
            model = (
                implementation.LocalFlux(pretrained=True)
                .eval()
                .to(memory_format=torch.channels_last)
            )
        else:
            model = model_for(name, "cpu")
        model.requires_grad_(False)
        model.quant_conv.weight.requires_grad_(True)
        generator = torch.Generator().manual_seed(411)
        records = []
        for image, anchor, dino_pairs in crops:
            mean, logvar = model.posterior(image)
            result = model.reconstruct(
                mean + torch.randn(mean.shape, generator=generator) * (logvar * 0.5).exp()
            )
            reconstruction = (result - image).abs().mean() + 0.25 * implementation.distance_vgg(
                loss, result, image
            )
            z = functional.avg_pool2d(mean, 2).flatten(2).transpose(1, 2)
            f = functional.avg_pool2d(anchor, 2).flatten(2).transpose(1, 2)
            difference = mean - anchor
            pairs = spatial(z)
            metrics = dict(
                reconstruction=reconstruction,
                direct=difference.square().mean(),
                centered=(difference - difference.mean((-2, -1), keepdim=True)).square().mean(),
                pooled=functional.avg_pool2d(difference, 2).square().mean(),
                token=1 - functional.cosine_similarity(z, f, dim=-1).mean(),
                dino=functional.relu((pairs - dino_pairs).abs() - 0.25).mean(),
                dino_exact=(pairs - dino_pairs).abs().mean(),
                flux=functional.relu((pairs - spatial(f)).abs() - 0.1).mean(),
            )
            row = {}
            for key, metric in metrics.items():
                direct, projection = torch.autograd.grad(
                    metric, (mean, model.quant_conv.weight), retain_graph=True
                )
                row[key] = dict(
                    value=float(metric.detach()),
                    mean=float(direct.norm()),
                    projection=float(projection.norm()),
                )
            records.append(row)
        values = {}
        for key in records[0]:
            values[key] = {}
            for kind in ("mean", "projection"):
                ratios = [a["reconstruction"][kind] / a[key][kind] for a in records]
                values[key][kind] = float(np.median(ratios))
            values[key]["value"] = float(np.mean([a[key]["value"] for a in records]))
            print(name, key, *(round(v, 5) for v in values[key].values()), flush=True)
        (output / f"{name}.json").write_text(
            json.dumps(dict(samples=records, summary=values), indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
