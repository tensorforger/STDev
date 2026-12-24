"""Validate the gradient of the training-only feature statistic against a spectral reference."""

import sys

import torch
from torch import Tensor

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from moments_v1 import Moments, matching_matrix, roots


def exact_loss(x: Tensor, y: Tensor, ridge: float) -> Tensor:
    """Matched [K,N,D] features to mean squared Gaussian Wasserstein distance per feature."""

    def covariance(v: Tensor) -> Tensor:
        """[K,N,D] samples to regularized [K,D,D] covariance."""
        centered = v - v.mean(1, keepdim=True)
        return centered.mT @ centered / v.shape[1] + ridge * torch.eye(v.shape[-1], dtype=v.dtype)

    a, b = covariance(x), covariance(y)
    values, vectors = torch.linalg.eigh(b)
    first = (vectors * values.sqrt()[:, None]) @ vectors.mT
    overlap = torch.linalg.eigvalsh(first @ a @ first).sqrt().sum(-1)
    distance = (x.mean(1) - y.mean(1)).square().sum(-1)
    return (distance + (a + b).diagonal(dim1=-2, dim2=-1).sum(-1) - 2 * overlap).mean() / x.shape[
        -1
    ]


def check() -> None:
    torch.manual_seed(681)
    for groups, sites, width in (
        (4, 120, 16),
        (5, 48, 64),
        (10, 512, 64),
        (12, 256, 128),
        (12, 1024, 128),
    ):
        values = torch.randn(groups, sites, width, dtype=torch.float64)
        samples = (values * 0.7 + torch.randn_like(values) * 0.6 + 0.08).requires_grad_()
        module = Moments(groups, width).double()
        spectral = exact_loss(samples, values, module.ridge)
        reference = torch.autograd.grad(spectral, samples)[0]
        approximate = module(samples, values)
        gradient = torch.autograd.grad(approximate, samples)[0]
        torch.testing.assert_close(gradient, reference, rtol=1e-6, atol=1e-10)
        assert module.mass.item() == 0 and not module.means.count_nonzero()
        module.active.fill_(1)
        for i in range(4):
            module(samples, values)
        expected = 1 + module.decay + module.decay**2 + module.decay**3
        assert abs(module.mass.item() - expected) < 1e-7
        torch.testing.assert_close(module(samples, values), approximate, rtol=1e-6, atol=1e-10)
        print(groups, sites, width, "max gradient error", float((gradient - reference).abs().max()))
    for width in (64, 128):
        identity = torch.eye(width)
        for effective_rank in (6, 32, 256):
            x = torch.randn(16, width, effective_rank)
            y = torch.randn_like(x)
            a = x @ x.mT / effective_rank + 0.05 * identity
            b = y @ y.mT / effective_rank + 0.05 * identity
            root, inverse = roots(a, identity, 20)
            matrix = matching_matrix(a, b, identity, 20)
            difference = matrix @ a @ matrix - b
            relative = difference.norm() / b.norm()
            assert relative < 5e-5
            print(
                width,
                effective_rank,
                "map relative error",
                relative.item(),
                "inverse error",
                float((root @ inverse - identity).abs().max()),
            )


if __name__ == "__main__":
    torch.set_num_threads(4)
    check()
