"""Measure the learned posterior noise in units of each channel's signal deviation."""

import argparse
import json
import sys

import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from edge_stages import regions
from noise import load_images, model_for


@torch.inference_mode()
def measure(name: str, images: torch.Tensor) -> dict:
    """24 CPU RGB crops [N,3,256,256] on [0,1] to aggregate latent noise and variation."""
    model = model_for(name, "cpu")
    low, high = regions(images)
    signals = []
    deviations = []
    for batch in images.split(2):
        rgb = batch * 2 - 1
        if hasattr(model, "posterior"):
            z, log_variance = model.posterior(rgb)
            sigma = torch.exp(log_variance * 0.5)
        elif name == "kvae":
            from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

            posterior = DiagonalGaussianDistribution(model.model.encoder(rgb))
            z, sigma = posterior.mean, posterior.std
        else:
            posterior = model.model.encode(rgb).latent_dist
            z, sigma = posterior.mean, posterior.std
        signals.append(z)
        deviations.append(sigma)
    means = torch.cat(signals)
    scale = means.std((0, 2, 3), keepdim=True)
    relative = torch.cat(deviations) / scale
    values = relative.square().mean(1).flatten(1)
    flat = values.gather(1, low).mean(1).sqrt()
    detailed = values.gather(1, high).mean(1).sqrt()

    def contrast(x: torch.Tensor) -> float:
        """Mean detailed / flat ratio on [N,32,32,32] unstandardized latent maps."""
        energy = x.square().mean(1).flatten(1)
        return float((energy.gather(1, high).mean(1) / energy.gather(1, low).mean(1)).sqrt().mean())

    return dict(
        relative_median=float(relative.median()),
        relative_rms=float(relative.square().mean().sqrt()),
        flat=float(flat.mean()),
        edge=float(detailed.mean()),
        mean_strength_ratio=contrast(means),
        posterior_ratio=contrast(relative),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    root = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "noise" / "edges"
    root.mkdir(exist_ok=True, parents=True)
    images = load_images("4klsdb", 64, 256)[torch.linspace(0, 63, 24).round().long()]
    for name in args.models:
        result = measure(name, images)
        print(name, {k: round(v, 5) for k, v in result.items()}, flush=True)
        (root / f"{name}_posterior.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
