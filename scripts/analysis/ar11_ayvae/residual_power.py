"""Measure fidelity and residual power on the full-frame paired AR11 diagnostics."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from stdev.paths import TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from coupling import FOLDER, crops, fidelity, inputs
from fit_covariance import covariance_gap


def magnitude(residual: torch.Tensor) -> torch.Tensor:
    """[B,32,128,128] standardized residual to [B,32,16,16,8,8] local Fourier magnitudes."""
    patches = residual.unfold(2, 8, 8).unfold(3, 8, 8).contiguous()
    return torch.fft.fft2(patches, norm="ortho").abs()


def measure(name: str) -> dict[str, float]:
    """Compare two draws per source to paired 1024² Ay means using the training normalization."""
    if Path(name).name != name or not name:
        raise ValueError(name)
    path = FOLDER / "full" / f"{name}.safetensors"
    metadata = json.loads(path.with_suffix(".json").read_text())
    source = metadata["condition"]
    if not metadata["full"] or source not in ("low", "qwen", "flux"):
        raise ValueError(metadata)
    values = load_file(path)["residual"].flatten(0, 1)
    table = load_file(TRAINING_DATA_DIRECTORY / "ayvae_4klsdb_20k" / f"{source}.safetensors")
    _, base, _ = inputs(source, full=True)
    colors = crops("ay", full=True).repeat_interleave(2, 0)
    target = (colors - table["center"] - base * table["scale"]) / table["residual"]
    delta = values - target
    error = (delta * table["residual"]).square().mean().item()
    paired = fidelity(path)
    if abs(error - paired["raw_mse"]) > 1e-5:
        raise ValueError("Mismatch in residual and raw coordinates")
    if metadata["temperature"] == 0 and paired["raw_spread"] > 1e-6:
        raise ValueError("Expected identical draws for a deterministic translator")
    return dict(
        raw_mse=paired["raw_mse"],
        spread=paired["raw_spread"],
        relative_rms=(values.norm() / target.norm()).item(),
        covariance_gap=covariance_gap(values, target),
        amplitude_mse=(magnitude(values) - magnitude(target)).square().mean().item(),
        normalized_mse=delta.square().mean().item(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names", nargs="+", help="Full-frame paired sample names, excluding extensions"
    )
    args = parser.parse_args()
    for name in args.names:
        scores = measure(name)
        print(name, " ".join(f"{key}={value:.6f}" for key, value in scores.items()), flush=True)


if __name__ == "__main__":
    main()
