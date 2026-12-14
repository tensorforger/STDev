"""Measure how much a fixed linear change of coordinates can alter a white-noise test."""

import argparse
import json
import sys

import torch
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/analysis/ar09_vae"))
from noise import decode, encode, load_images, metrics, model_for


def covariance(values: torch.Tensor) -> torch.Tensor:
    """[B,C,H,W] features to [C,C] channel covariance in float64."""
    x = values.movedim(1, -1).reshape(-1, values.shape[1]).double()
    x = x - x.mean(0)
    return x.T @ x / len(x)


def power(matrix: torch.Tensor, exponent: float) -> torch.Tensor:
    """[C,C] real SPD matrix to the same shape raised to a scalar power."""
    values, basis = torch.linalg.eigh(matrix)
    assert values.min() > 0
    return (basis * values.pow(exponent)) @ basis.T


def apply(matrix: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """[C,C] coordinate transform on [B,C,H,W] float features preserves shape."""
    return functional.conv2d(values, matrix.float()[:, :, None, None])


def maps(latents: torch.Tensor, gradients: torch.Tensor) -> dict[str, torch.Tensor]:
    """Calibration latents and pixel cotangents [B,C,H,W] to [C,C] channel transforms."""
    latent_covariance = covariance(latents)
    gradient_covariance = covariance(gradients)
    root = power(latent_covariance, 0.5)
    inv_root = power(latent_covariance, -0.5)
    signal = root @ gradient_covariance @ root
    eigen, basis = torch.linalg.eigh(signal)
    rotation = torch.ones((1, 1), dtype=latent_covariance.dtype)
    while len(rotation) < len(latent_covariance):
        rotation = torch.kron(rotation, latent_covariance.new_tensor([[1, 1], [1, -1]]))
    assert eigen.min() > 0 and len(rotation) == len(latent_covariance)
    rotation /= len(latent_covariance) ** 0.5
    output = {
        "native": torch.eye(len(latent_covariance), dtype=latent_covariance.dtype),
        "standard": torch.diag(latent_covariance.diagonal().rsqrt()),
        "white": inv_root,
    }
    for strength in [0.25, 0.50, 0.75, 1.0]:
        transform = rotation @ (eigen.pow(strength / 4)[:, None] * basis.T) @ inv_root
        transformed = transform @ latent_covariance @ transform.T
        output[f"linear_{strength}"] = transform / transformed.diagonal().mean().sqrt()
    return output


def evaluate(name: str, images: torch.Tensor) -> dict:
    """CPU calibration and test split of [96,3,256,256] crops in [0,1]."""
    model = model_for(name, "cpu").eval().requires_grad_(False)
    latents = torch.cat([encode(model, x) for x in images.split(2)])
    calibration = latents[:64]
    test = latents[64:]
    gradients = []
    generator = torch.Generator().manual_seed(7)
    for batch in calibration[:24].split(2):
        batch = batch.detach().requires_grad_()
        if hasattr(model, "posterior"):
            decoded = decode(model, batch)
        else:
            decoded = model._decode(batch.unsqueeze(2))[:, :3, 0].clamp(0, 1)
            assert torch.equal(decoded.detach(), decode(model, batch))
        cotangent = torch.empty_like(decoded).bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
        gradients.append(torch.autograd.grad(decoded, batch, cotangent)[0])
    transforms = maps(calibration, torch.cat(gradients))
    clean = torch.cat([decode(model, x) for x in test.split(2)])
    white = torch.randn(test.shape, generator=torch.Generator().manual_seed(9))
    output = {}
    for mode, matrix in transforms.items():
        inverse = torch.linalg.inv(matrix)
        values = apply(matrix, calibration)
        scale = values.std((0, 2, 3), keepdim=True)
        spectrum = torch.linalg.eigvalsh(covariance(values / scale))
        rank = spectrum.sum().square() / spectrum.square().sum()
        reconstruction = apply(inverse, apply(matrix, test))
        error = (test - reconstruction).square().mean().sqrt()
        assert error < 1e-5
        perturbed = apply(inverse, apply(matrix, test) + white * scale * 0.1)
        noisy = torch.cat([decode(model, batch) for batch in perturbed.split(2)])
        result = metrics(clean, noisy)
        record = dict(
            rank=rank.item(),
            condition=(spectrum[-1] / spectrum[0]).item(),
            roundtrip_rms=error.item(),
            psnr=sum(result["psnr"]) / len(test),
            p99=sum(result["p99_delta"]) / len(test),
        )
        print(name, mode, {key: round(value, 6) for key, value in record.items()}, flush=True)
        output[mode] = record
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    torch.manual_seed(9)
    images = load_images("4klsdb", 96, 256)
    images = images[torch.randperm(len(images))]
    record = evaluate(args.model, images)
    root = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "noise" / "coordinates"
    root.mkdir(exist_ok=True, parents=True)
    (root / f"{args.model}.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
