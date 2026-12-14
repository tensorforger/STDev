"""Measure how much of a VAE update the VGG Gram term can rotate at two texture weights."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import load_images, model_for
from scratch_alignment import compare, source

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "gradients" / "texture"


def model_state(name: str) -> nn.Module:
    if name == "initial_wit":
        implementation = source("0113")
        torch.manual_seed(implementation.SEED)
        model = implementation.Pyramid()
    elif name == "initial_flux":
        implementation = source("0103")
        torch.manual_seed(implementation.SEED)
        model = implementation.LocalFlux(pretrained=True)
    else:
        model = model_for(name, "cpu")
    return model.eval().to(memory_format=torch.channels_last).requires_grad_(False)


def metrics(small: torch.Tensor, large: torch.Tensor) -> dict:
    """Decompose equal-shaped gradients of the 0.6 and 2.4 losses into texture and other terms."""
    gram = (large - small) / 3
    base = small - gram
    mild = compare(gram, base)
    strong = compare(large, small)
    return dict(
        relative_mild=mild["relative"],
        relative_strong=4 * mild["relative"],
        cosine=mild["cosine"],
        total_rotation=strong["cosine"],
        multiplier=strong["relative"],
    )


def measure(name: str, images: torch.Tensor, perceptual: nn.Module) -> None:
    """CPU fp32 [N,3,256,256] 4KLSDB RGB on [-1,1] with fixed matched Gaussian draws."""
    network = model_state(name)
    if hasattr(network, "quant_conv"):
        encoder = network.quant_conv.weight
        decoder = network.decoder.conv_out.weight
    else:
        encoder = network.encoder[-1].weight
        decoder = network.decoder[-2].weight
    encoder.requires_grad_(True)
    decoder.requires_grad_(True)
    objectives = [source("0113").distance_vgg, source("0103").distance_vgg]
    generator = torch.Generator().manual_seed(411)
    records = []
    for batch in images.split(4):
        mean, logvar = network.posterior(batch)
        latent = mean + torch.randn(mean.shape, generator=generator) * (0.5 * logvar).exp()
        output = network.reconstruct(latent)
        kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean()
        common = (output - batch).abs().mean() + 1e-4 * kl
        variables = dict(rgb=output, latent=latent, encoder=encoder, decoder=decoder)
        gradients = []
        losses = []
        for i, objective in enumerate(objectives):
            loss = common + 0.25 * objective(perceptual, output, batch)
            losses.append(loss.item())
            gradients.append(
                torch.autograd.grad(loss, tuple(variables.values()), retain_graph=i == 0)
            )
        values = {key: metrics(a, b) for key, a, b in zip(variables, *gradients, strict=True)}
        records.append(dict(losses=losses, **values))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / f"{name}.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    for key in ("rgb", "latent", "encoder", "decoder"):
        print(
            name,
            key,
            *(
                round(float(np.median([record[key][field] for record in records])), 3)
                for field in records[0][key]
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    source("0113")
    images = (2 * load_images("4klsdb", 18, 256)[1:-1] - 1).contiguous(
        memory_format=torch.channels_last
    )
    perceptual = (
        _LPIPS(net="vgg").eval().requires_grad_(False).to(memory_format=torch.channels_last)
    )
    print("model layer mild/base strong/base cosine change_cosine change_norm", flush=True)
    for name in args.models:
        measure(name, images, perceptual)


if __name__ == "__main__":
    main()
