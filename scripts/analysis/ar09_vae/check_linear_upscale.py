"""Check the layout and the exact noise integral for the local 2× control."""

import sys
from pathlib import Path

import torch
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).parent))
from linear_upscale import COUNT, LEVELS, design, fit, tile, velocity


def layout() -> None:
    torch.manual_seed(394)
    low = torch.randn(4, 32, 12, 12)
    expected = functional.unfold(functional.pad(low, (1, 1, 1, 1), mode="replicate"), 3)
    torch.testing.assert_close(design(low), expected.transpose(1, 2).reshape(-1, 288).double())
    rgb = torch.randint(0, 256, (3, 3, 64, 64), dtype=torch.uint8)
    patches = rgb.unfold(2, 16, 16).unfold(3, 16, 16)
    torch.testing.assert_close(
        tile(rgb, 16), patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 768).double()
    )


def integrated_error() -> None:
    """Check the spectral formula by a direct solve on draws of mean zero and covariance I."""
    width = 128
    transform = torch.randn((width, width), dtype=torch.float64) / width**0.5
    features = torch.randn(768, width, dtype=torch.float64)
    values = (features * 0.15 + 0.35) @ transform + torch.randn_like(features) @ transform
    queries = torch.randn(COUNT, width, dtype=torch.float64)
    target = (queries * 0.15 + 0.35) @ transform + torch.randn_like(queries) @ transform
    weight, bias = fit(features, values)
    error = values - features @ weight - bias
    mean = queries @ weight + bias
    results = velocity(error, target - mean, target)
    covariance = error.T @ error / len(error)
    identity = torch.eye(width, dtype=torch.float64)
    draws = torch.cat([identity, -identity], 0) * width**0.5
    for sigma in LEVELS:
        alpha = 1 - sigma
        mixture = alpha * target[:, None] + sigma * draws
        factor = torch.linalg.solve(alpha**2 * covariance + sigma**2 * identity, covariance)
        clean = mean[:, None] + alpha * ((mixture - alpha * mean[:, None]) @ factor)
        expected = (mixture - clean) / sigma
        reference = mixture * (sigma - alpha) / (sigma**2 + alpha**2)
        for name, prediction in (("linear", expected), ("isotropic", reference)):
            computed = (prediction - (draws - target[:, None])).square().mean((1, 2))
            match = torch.tensor(results[f"{name}_{sigma}"], dtype=torch.float64)
            torch.testing.assert_close(match, computed, rtol=0, atol=2e-12)
            print(name, sigma, (match - computed).abs().max().item())


if __name__ == "__main__":
    layout()
    integrated_error()
