"""AR9 VGG feature and normalized Gram reconstruction distances."""

import torch
from torchmetrics.functional.image.lpips import _LPIPS, _normalize_tensor


def distance_vgg(
    perceptual: _LPIPS, result: torch.Tensor, image: torch.Tensor, gram: float = 2.4
) -> torch.Tensor:
    """Compare RGB tensors [B,3,H,W] on the [-1,1] scale and return a scalar."""
    predicted = perceptual.scaling_layer(result)
    target = perceptual.scaling_layer(image)
    distance = result.new_zeros((), dtype=torch.float32)
    for index in range(5):
        transform = getattr(perceptual.net, f"slice{index + 1}")
        predicted = transform(predicted)
        target = transform(target)
        source = _normalize_tensor(predicted)
        reference = _normalize_tensor(target)
        error = perceptual.lins[index]((source - reference).square()).float().mean()
        distance = distance + error
        if index < 3:
            generated = source.flatten(2)
            real = reference.flatten(2)
            count = real.shape[-1]
            difference = (
                (generated @ generated.transpose(1, 2)).float()
                - (real @ real.transpose(1, 2)).float()
            ) / count
            texture = (difference.square().sum((1, 2)) + 1e-10).sqrt().mean()
            distance = distance + gram * texture
    return distance
