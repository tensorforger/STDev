"""Estimate phase sensitivity of three isolated 32-channel shortcuts on CPU."""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).parent))
from noise import load_images
from seams import gradient_profile, phase_profile, summarize


def deviations(impulse: np.ndarray, scale: int) -> np.ndarray:
    """Relative variation of per-phase variances for an impulse response."""
    energies = np.array([(impulse[i::scale] ** 2).sum() for i in range(scale)])
    return energies / energies.mean() - 1


def constraints(low: np.ndarray) -> np.ndarray:
    """Balance DC, stopband, even-lag orthogonality and sensitivity at two scales."""
    length = len(low)
    positions = np.arange(length)
    alternating = (-1.0) ** positions
    covariance = np.correlate(low, low, "full")[length - 1 :: 2]
    covariance[0] -= 1
    response = np.abs(np.fft.rfft(low, 128))
    second = np.convolve(low, np.stack([low, np.zeros(length)], axis=1).ravel()[:-1])
    return np.concatenate(
        (
            [
                200 * (low.sum() - 2**0.5),
                500 * (low @ alternating),
                20 * (low @ (alternating * positions)) / length,
            ],
            100 * covariance,
            15 * deviations(low, 2),
            5 * deviations(second, 4),
            10 * deviations(np.diff(low, prepend=0, append=0), 2),
            6 * deviations(np.diff(second, prepend=0, append=0), 4),
            response[38:],
            2 * response[50:],
            0.1 * (positions - (length - 1) * 0.5) * low,
        )
    )


def fit() -> list[float]:
    """Obtain the 12 coefficients using only filter properties, without image supervision."""
    length = 12
    positions = np.arange(length) - (length - 1) / 2
    generator = np.random.default_rng(42)
    trials = []
    for index in range(3):
        offset = positions + (index - 0.7) * 0.5
        target = np.sinc(offset / 2) * np.sinc(offset / (length / 2 + 1)) / np.sqrt(2)
        initial = target + 0.01 * generator.standard_normal(length)
        trials.append(least_squares(constraints, initial, max_nfev=150))
    return min(trials, key=lambda trial: trial.cost).x.tolist()


def wavelet_filters(low: list[float]) -> torch.Tensor:
    """Build 32 overlapping stride-eight analysis and synthesis filters [32,3,38,38]."""
    high = [value * (-1) ** index for index, value in enumerate(low[::-1])]
    low_wave, high_wave = torch.tensor(low), torch.tensor(high)
    color = functional.normalize(
        torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, -1.0], [1.0, -2.0, 1.0]])
    )
    width = 3 * len(low) + 2
    border = (width - 8) // 2

    def offsets(wave: torch.Tensor, spacing: int) -> list[torch.Tensor]:
        """Centered wave [K] shifted to align one of the 8/spacing subpixels."""
        result = []
        for index in range(8 // spacing):
            left = border - (len(wave) - spacing) // 2 + index * spacing
            result.append(functional.pad(wave, (left, width - len(wave) - left)))
        return result

    def compose(wave: torch.Tensor) -> torch.Tensor:
        """A low-pass applied on the half grid after a length-K wave to [3K-2]."""
        return functional.conv_transpose1d(
            low_wave[None, None], wave[None, None], stride=2
        ).flatten()

    fine = offsets(low_wave, 2)
    smooth = offsets(compose(low_wave), 4)
    detail = offsets(compose(high_wave), 4)
    filters = []
    for channel, rows, columns in (
        (0, fine, fine),
        (0, detail, smooth),
        (0, smooth, detail),
        (1, smooth, smooth),
        (2, smooth, smooth),
    ):
        for y in rows:
            for x in columns:
                filters.append(torch.einsum("c,h,w->chw", color[channel], y, x))
    return torch.stack(filters)


def cosine(modified: bool) -> torch.Tensor:
    """Hard or 50%-overlapped modified transform [32,3,8,8] or [32,3,16,16]."""
    color = functional.normalize(
        torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, -1.0], [1.0, -2.0, 1.0]])
    )
    position = torch.arange(16 if modified else 8).float() + 0.5
    frequency = torch.arange(8).float()[:, None]
    if modified:
        waves = (
            0.5
            * torch.sin(torch.pi * position / 16)
            * torch.cos(torch.pi * (position + 4) * (frequency + 0.5) / 8)
        )
    else:
        waves = functional.normalize(torch.cos(torch.pi * position * frequency / 8))
    coords = sorted(((i, j) for i in range(8) for j in range(8)), key=lambda p: (sum(p), max(p)))
    return torch.stack(
        [
            torch.einsum("c,h,w->chw", channel, waves[i], waves[j])
            for channel, count in zip(color, (22, 6, 4), strict=True)
            for i, j in coords[:count]
        ]
    )


def evaluate(name: str, images: torch.Tensor, filters: torch.Tensor) -> None:
    """Use CPU RGB [N,3,256,256] in [0,1] and [32,3,K,K] stride-eight filters."""
    pad = (filters.shape[-1] - 8) // 2
    code = functional.conv2d(images * 2 - 1, filters, stride=8, padding=pad)
    deviation = code[:, :, 3:-3, 3:-3].std((0, 2, 3), keepdim=True)
    truth = images[:, :, 24:-24, 24:-24]

    def decode(latents: torch.Tensor) -> torch.Tensor:
        """[B,32,32,32] unscaled to interior RGB [B,3,208,208] in [0,1]."""
        rgb = functional.conv_transpose2d(latents, filters, stride=8, padding=pad)
        return ((rgb[:, :, 24:-24, 24:-24] + 1) / 2).clamp(0, 1)

    recon = decode(code)
    torch.manual_seed(710)
    response = decode(code + torch.randn_like(code) * 0.1 * deviation) - recon
    ratios = summarize(gradient_profile(response, 8), phase_profile(response, 8))
    values = (
        -10 * (recon - truth).square().mean().log10(),
        -10 * response.square().mean().log10(),
        ratios["ratio"],
        ratios["max_min"],
        ratios["pixel_max_min"],
        deviation.max() / deviation.min(),
    )
    print(name, *(round(float(x), 4) for x in values), flush=True)


def main() -> None:
    low = fit()
    print("12 taps", low)
    images = load_images("4klsdb", 128, 256)
    print("basis pooledPSNR noisePSNR G10 grad_ratio pixel_ratio channel_ratio")
    evaluate("DCT", images, cosine(False))
    evaluate("MDCT", images, cosine(True))
    evaluate("FIR", images, wavelet_filters(low))


if __name__ == "__main__":
    main()
