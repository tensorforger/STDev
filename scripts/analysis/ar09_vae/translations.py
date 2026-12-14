"""Recheck one-pixel latent drift on independent crops in both spatial directions."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import load_images
from probe import encode, load_model, per_channel


def drift(reference: torch.Tensor, translated: torch.Tensor, direction: str, margin: int) -> dict:
    """[B,32,h,w] fp32 posterior means before and after a one-pixel shift to drift statistics."""
    assert direction in {"x", "y"}
    index = slice(margin, -margin)
    offset = slice(margin + 1, -margin + 1)
    original = reference[:, :, index, index]
    other = translated[:, :, index, index]
    neighbor = (
        reference[:, :, index, offset] if direction == "x" else reference[:, :, offset, index]
    )
    _, scale = per_channel(original)
    displacement = (other - original) / scale
    delta = (neighbor - original) / scale
    coefficient = (displacement * delta).sum() / delta.square().sum()
    residual = displacement - coefficient * delta
    fractional = displacement - 0.125 * delta
    return dict(
        rms=float(displacement.square().mean().sqrt()),
        fractional_rms=float(fractional.square().mean().sqrt()),
        coefficient=float(coefficient),
        explained=float(1 - residual.square().mean() / displacement.square().mean()),
        image_rms=displacement.flatten(1).square().mean(1).sqrt().tolist(),
    )


@torch.inference_mode()
def measure(model: torch.nn.Module, rgb: torch.Tensor, side: int, margin: int) -> dict:
    """[B,3,H,W] RGB in [0,1] with H,W > side to horizontal and vertical drift at fixed scale."""
    base = encode(model, rgb[:, :, :side, :side])
    right = encode(model, rgb[:, :, :side, 1 : side + 1])
    below = encode(model, rgb[:, :, 1 : side + 1, :side])
    return dict(x=drift(base, right, "x", margin), y=drift(base, below, "y", margin))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    output = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "translations"
    output.mkdir(exist_ok=True, parents=True)
    data = BENCHMARK_DATA_DIRECTORY / "ar09_imagenette_128"
    manifest = json.loads((data / "manifest.json").read_text())
    original = np.load(data / "rgb.npy", mmap_mode="r")
    assert original.shape == (1, 3925, 128, 128, 3) and len(manifest["classes"]) == 10
    indices = np.random.default_rng(20261212).choice(3925, size=64, replace=False)
    subset = torch.from_numpy(original[0, indices, 7:121, 7:121]).permute(0, 3, 1, 2).float() / 255
    photos = load_images("4klsdb", 18, 258)[1:-1]
    for name in args.models:
        model = load_model(name)
        records = dict(
            vae=name,
            imagenette_indices=indices.tolist(),
            photos=measure(model, photos, 256, 4),
            imagenette=measure(model, subset, 112, 3),
        )
        print(
            name,
            *[
                (
                    group,
                    axis,
                    round(row["rms"], 4),
                    round(row["coefficient"], 3),
                    round(row["explained"], 3),
                )
                for group in ("photos", "imagenette")
                for axis, row in records[group].items()
            ],
            flush=True,
        )
        (output / f"{name}.json").write_text(json.dumps(records, indent=2, allow_nan=False))
        del model


if __name__ == "__main__":
    main()
