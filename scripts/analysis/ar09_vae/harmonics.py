"""Measure detail transfer near the VAE grid harmonics on photographed textures."""

import argparse
import json
import sys
from pathlib import Path

import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from fidelity import SIZE, SOURCE, image_folder, spectrum


def bands() -> list[tuple[int, int, torch.Tensor]]:
    """Return bool [1024,1024] Fourier masks pooled across the four axial directions."""
    axis = torch.fft.fftfreq(SIZE).abs() * SIZE
    larger = torch.maximum(axis[None, :], axis[:, None])
    smaller = torch.minimum(axis[None, :], axis[:, None])
    masks = []
    for multiple in (1, 2, 3):
        distance = ((larger - multiple * SIZE // 8) ** 2 + smaller**2).sqrt()
        for low, high in ((0, 3), (3, 8), (8, 16), (16, 32)):
            masks.append((multiple, low, (distance >= low) & (distance < high)))
    return masks


def summarize(target: torch.Tensor, output: torch.Tensor) -> list[dict]:
    """Two [N,1024,1024] luma spectra to paired transfer and error by frequency region."""
    rows = []
    for multiple, radius, mask in bands():
        source = target[:, mask].cdouble()
        result = output[:, mask].cdouble()
        variance = source.abs().square().sum(1)
        power = result.abs().square().sum(1)
        cross = (source.conj() * result).real.sum(1)
        gain = cross.sum() / variance.sum()
        relative = power.sum() / variance.sum()
        transfer = cross / variance
        rows.append(
            dict(
                harmonic=multiple,
                radius=radius,
                bin_count=int(mask.sum()),
                gain=float(gain),
                power=float(relative),
                median_gain=float(transfer.median()),
                correlation=float(gain / relative.sqrt()),
                error=float(relative - 2 * gain + 1),
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    base = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "harmonics"
    base.mkdir(exist_ok=True, parents=True)
    reference = spectrum(SOURCE)
    validation = summarize(reference, reference)
    assert all(abs(entry["gain"] - 1) < 1e-8 for entry in validation)
    for name in args.models:
        rows = summarize(reference, spectrum(image_folder(name)))
        (base / f"{name}.json").write_text(json.dumps(rows, indent=2))
        for key in ("gain", "median_gain", "correlation"):
            print(name, key, *[round(row[key], 3) for row in rows], flush=True)


if __name__ == "__main__":
    main()
