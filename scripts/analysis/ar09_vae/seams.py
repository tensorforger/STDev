"""Measure whether latent errors produce extra RGB jumps at regular spatial intervals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "noise"


def gradient_profile(error: torch.Tensor, period: int) -> torch.Tensor:
    """RGB errors [B,3,H,W] in [-1,1] to per-image gradient energy [B,period] in byte units².

    Phase zero is the jump from coordinate period - 1 to period. Combine horizontal and vertical
    differences. A missing neighbor at the outer edge contributes neither a gradient nor a count.
    """
    profiles = []
    for axis in (2, 3):
        horizontal = error.transpose(2, axis)
        energy = horizontal.diff(dim=2).square().mean((1, 3))
        phases = [energy[:, (phase - 1) % period :: period].mean(1) for phase in range(period)]
        profiles.append(torch.stack(phases, 1))
    return (profiles[0] + profiles[1]) * (255**2 / 2)


def phase_profile(error: torch.Tensor, period: int) -> torch.Tensor:
    """RGB errors [B,3,H,W] in [-1,1] to phase energy [B,period,period] in byte units²."""
    batch, channels, height, width = error.shape
    cells = error.reshape(batch, channels, height // period, period, width // period, period)
    return cells.square().mean((1, 2, 4)) * 255**2


def summarize(energy: torch.Tensor, pixel_energy: torch.Tensor) -> dict:
    """Gradient [B,P] and pixel [B,P,P] energy in byte units² to pooled RMS and ratios."""
    pixels = pixel_energy.double().mean(0).sqrt()
    rms = energy.double().mean(0).sqrt()
    interior = rms[1:].square().mean().sqrt()
    return dict(
        pixel_max_min=(pixels.max() / pixels.min().clamp_min(1e-12)).item(),
        pixel_phases=pixels.tolist(),
        boundary=rms[0].item(),
        interior=interior.item(),
        ratio=(rms[0] / interior.clamp_min(1e-12)).item(),
        max_min=(rms.max() / rms.min().clamp_min(1e-12)).item(),
        phases=rms.tolist(),
        per_image_energy=energy.tolist(),
    )


def read(path: Path) -> torch.Tensor:
    """Load RGB from a PNG as CPU [1,3,H,W] in [0,1]."""
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None].float() / 255


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=350)
    parser.add_argument("--tag", default="")
    parser.add_argument("models", nargs="*", default=["flux2", "qwen", "0003", "0018", "0022"])
    args = parser.parse_args()
    folder = ROOT / f"axis_{args.index:04d}_cpu"
    if args.tag:
        assert args.tag.replace("-", "").isalnum()
        folder = folder / args.tag
    source = read(
        BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_flux2_2x" / "ground_truth" / f"{args.index:04d}.png"
    )
    for name in args.models:
        clean = read(folder / f"{name}_mean_0.png")
        period = 16 if name == "qwen" else 8
        values = {
            "clean": summarize(
                gradient_profile(clean - source, period), phase_profile(clean - source, period)
            )
        }
        for mode in ("mean", "channel"):
            levels = json.loads((folder / f"{name}.json").read_text()).get(
                "levels", [0, 10, 20, 50]
            )
            for level in levels[1:]:
                error = read(folder / f"{name}_{mode}_{level}.png") - clean
                record = summarize(gradient_profile(error, period), phase_profile(error, period))
                values[f"{mode}_{level}"] = record
                print(
                    name,
                    mode,
                    level,
                    *[
                        round(record[key], 3)
                        for key in ("boundary", "interior", "ratio", "max_min", "pixel_max_min")
                    ],
                )
        (folder / f"{name}_seams.json").write_text(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
