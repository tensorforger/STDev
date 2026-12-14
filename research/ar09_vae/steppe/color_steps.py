"""Measure coherent color steps at eight-pixel boundaries and equally spaced midpoints."""

import torch

CONDITIONS = ("original", "prediction", "source_mask")


def regions(pixels: torch.Tensor, phase: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer-valued float [B,H,W,3] RGB on [0,255] to smooth masks and squared step numerators [B,H/8,W/8−1]."""
    count, height, width, channels = pixels.shape
    assert height % 8 == width % 8 == 0 and channels == 3 and phase in (0, -4, 4)
    shape = (count, height // 8, 8, width // 8 - 1, 3)
    start = 8 + phase
    end = width + phase
    left = pixels[:, :, start - 1 : end - 1 : 8]
    right = pixels[:, :, start:end:8]
    before = (left - pixels[:, :, start - 2 : end - 2 : 8]).square()
    after = (pixels[:, :, start + 1 : end + 1 : 8] - right).square()
    local = (before + after).reshape(shape).sum((2, 4))
    change = (right - left).reshape(shape).sum(2).square().sum(-1)
    return local < 4**2 * (2 * 8 * 3), change


def counts(smooth: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
    """[B,H/8,W/8−1] masks and integer energies to [B,4] totals at 4 and 8 byte thresholds."""
    selected = energy * smooth
    totals = torch.stack(
        [smooth, selected >= 4**2 * (8 * 8 * 3), selected >= 8**2 * (8 * 8 * 3), selected], dim=-1
    )
    return totals.sum((1, 2), dtype=torch.float64)


def measure(prediction: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    """Rounded [B,3,H,W] RGB on [0,1] to [B,3 conditions,2 phases,4 counts] per photograph."""
    assert prediction.shape == original.shape
    predicted = (prediction * 255).round().movedim(1, -1)
    truth = (original * 255).round().movedim(1, -1)
    groups = []
    for phase in (0, 4, -4):
        directions = []
        for axis in (1, 2):
            mask, reference = regions(truth.transpose(2, axis), phase)
            own, signal = regions(predicted.transpose(2, axis), phase)
            directions.append(
                torch.stack(
                    [counts(mask, reference), counts(own, signal), counts(mask, signal)], dim=1
                )
            )
        groups.append(directions[0] + directions[1])
    result = torch.stack([groups[0], (groups[1] + groups[2]) / 2], dim=2)
    result[:, :, :, 3] /= 8 * 8 * 3
    return result
