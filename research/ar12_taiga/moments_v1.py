"""Distribution matching with moving feature moments and a detached Gaussian transport map."""

import torch
from torch import Tensor, nn


def symmetric(matrix: Tensor) -> Tensor:
    """Symmetrize the last two axes of [...,D,D]."""
    return (matrix + matrix.mT) * 0.5


def roots(matrix: Tensor, identity: Tensor, iterations: int) -> tuple[Tensor, Tensor]:
    """Fixed-iteration Newton–Schulz roots with no host synchronization.

    args:
        matrix: symmetric positive-definite matrices [K,D,D], FP32 or FP64
        identity: [D,D] identity matrix of matching dtype and device
        iterations: fixed number of matrix iterations
    returns:
        square_root, inverse_square_root: [K,D,D] each
    """
    magnitude = matrix.square().sum((-2, -1), keepdim=True).sqrt().clamp_min(1e-12)
    current = matrix / magnitude
    inverse = identity
    for _ in range(iterations):
        correction = 1.5 * identity - 0.5 * (inverse @ current)
        current = current @ correction
        inverse = correction @ inverse
    factor = magnitude.sqrt()
    return symmetric(current) * factor, symmetric(inverse) / factor


def matching_matrix(
    generated: Tensor, reference: Tensor, identity: Tensor, iterations: int
) -> Tensor:
    """[K,D,D] regularized covariances to linear maps taking generated covariance to reference."""
    first, inverse = roots(generated, identity, iterations)
    middle = symmetric(first @ reference @ first)
    root, _ = roots(middle, identity, iterations)
    return symmetric(inverse @ root @ inverse)


class Moments(nn.Module):
    """Track running paired moments. Only current predictions receive a gradient."""

    def __init__(
        self,
        groups: int,
        width: int = 64,
        decay: float = 0.97,
        ridge: float = 0.05,
        iterations: int = 20,
    ) -> None:
        super().__init__()
        if not 0 <= decay < 1 or ridge <= 0 or groups < 1 or width < 2 or iterations < 1:
            raise ValueError((decay, ridge, groups, width, iterations))
        self.decay = decay
        self.ridge = ridge
        self.iterations = iterations
        self.register_buffer("identity", torch.eye(width))
        self.register_buffer("means", torch.zeros(2 * groups, 1, width))
        self.register_buffer("second", torch.zeros(2 * groups, width, width))
        self.register_buffer("mass", torch.zeros(()))
        self.register_buffer("active", torch.zeros(()))

    @torch.no_grad()
    def displacement(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Return per-site residuals [K,N,D] for generated and real frozen feature groups [K,N,D]."""
        values = torch.cat((prediction, target), 0)
        if values.shape[0] != len(self.means) or values.shape[2] != self.means.shape[2]:
            raise ValueError(values.shape)
        observed_mean = values.mean(1, keepdim=True)
        products = (values.mT @ values) / values.shape[1]
        mass = self.mass * self.decay + 1
        weight = mass.reciprocal()
        means = self.means.lerp(observed_mean, weight)
        moment = self.second.lerp(products, weight)
        self.mass.lerp_(mass, self.active)
        self.means.lerp_(means, self.active)
        self.second.lerp_(moment, self.active)
        covariance = symmetric(moment - means.mT @ means) + self.identity * self.ridge
        generated, reference = covariance.chunk(2, dim=0)
        transport = matching_matrix(generated, reference, self.identity, self.iterations)
        current, desired = means.chunk(2, dim=0)
        return prediction - ((prediction - current) @ transport + desired)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        """[K,N,D] grouped neural features to the scalar mean squared transport displacement."""
        with torch.autocast(prediction.device.type, enabled=False):
            dtype = self.means.dtype
            x = prediction.to(dtype)
            y = target.to(dtype)
            shift = self.displacement(x, y)
            destination = x.detach() - shift
            return (x - destination).square().mean()
