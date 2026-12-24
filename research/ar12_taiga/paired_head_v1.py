"""Rank matched real and reconstructed patches while varying the independent hinge weight."""

import torch
from torch import Tensor
from torch.nn import functional


def criterion(real: Tensor, predicted: Tensor, ranking: float) -> Tensor:
    """Paired signed logits of shape [B,...] to a scalar discriminator loss.

    The balanced hinge and softplus ranking derivatives coincide when
    both logits are zero. The generator still maximizes its own score.
    """
    if real.shape != predicted.shape or not 0 <= ranking <= 1:
        raise ValueError((real.shape, predicted.shape, ranking))
    relative = functional.softplus(predicted - real).mean()
    if ranking == 1:
        return relative
    hinge = 0.5 * (functional.relu(1 - real).mean() + functional.relu(1 + predicted).mean())
    if not ranking:
        return hinge
    return torch.lerp(hinge, relative, ranking)
