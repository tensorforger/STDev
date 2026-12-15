"""Decompose errors relative to a paired reference in calibrated AR11 residual coordinates."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).parent))
from coupling import FOLDER


def split_energy(error: torch.Tensor) -> dict[str, float]:
    """Break [images,2,32,128,128] standardized residual errors into orthogonal square block components."""
    if error.ndim != 5 or error.shape[1:] != (2, 32, 128, 128):
        raise ValueError(error.shape)
    image = error.mean((-1, -2))
    color = image.mean((0, 1))
    result = dict(
        bias=color.square().mean().item(),
        per_image=(image.mean(1) - color).square().mean().item(),
        per_draw=(image - image.mean(1, keepdim=True)).square().mean().item(),
    )
    previous = image.square().mean().item()
    for side in (8, 2, 1):
        block = error.unflatten(-1, (-1, side)).unflatten(-3, (-1, side)).mean((-1, -3))
        energy = block.square().mean().item()
        result[f"block_{side}"] = energy - previous
        previous = energy
    total = error.square().mean().item()
    assert abs(sum(result.values()) - total) < 1e-6 and min(result.values()) > -1e-7
    result["total"] = total
    return result


def compare(reference: Path, candidate: Path) -> dict[str, float]:
    """Assess one paired prediction against the frozen one-call teacher on identical full-frame draws."""
    info = json.loads(reference.with_suffix(".json").read_text())
    row = json.loads(candidate.with_suffix(".json").read_text())
    for key in ("full", "condition", "temperature", "steps", "source", "seed"):
        assert info[key] == row[key], (key, info[key], row[key])
    assert info["full"] and info["condition"] == "low" and info["steps"] == 1
    teacher = load_file(reference)["residual"]
    prediction = load_file(candidate)["residual"]
    return split_energy(prediction - teacher)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reference", help="Name of full-frame reference in the coupling cache, without extension."
    )
    parser.add_argument("candidates", nargs="+")
    options = parser.parse_args()
    base = FOLDER / "full"
    for name in [options.reference, *options.candidates]:
        if not name or Path(name).name != name:
            raise ValueError(name)
    for name in options.candidates:
        values = compare(
            base / (options.reference + ".safetensors"), base / (name + ".safetensors")
        )
        print(name, " ".join(f"{key}={value:.6f}" for key, value in values.items()), flush=True)


if __name__ == "__main__":
    main()
