"""Look for excess color transitions in roundtrip residuals at latent attention boundaries."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import torch
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from fidelity import COUNT, SOURCE, image_folder
from seams import gradient_profile

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae"


def read(folder: Path) -> torch.Tensor:
    """First 32 RGB roundtrip images as [N,3,1024,1024] float32 in [0,1]."""
    images = []
    for index in range(COUNT):
        bgr = cv2.imread(str(folder / f"{index:04d}.png"))
        images.append(torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    return torch.stack(images).permute(0, 3, 1, 2).float() / 255


def measure(residual: torch.Tensor, scale: int, period: int) -> dict:
    """RGB residuals [N,3,1024/scale,1024/scale] in [-1,1] to pooled phase energies."""
    values = gradient_profile(residual, period // scale).double()
    average = values.mean(0)
    boundary = average[0].sqrt()
    interior = average[1:].mean().sqrt()
    midpoint = average[len(average) // 2].sqrt()
    ratios = (values[:, 0] / values[:, 1:].mean(1).clamp_min(1e-12)).sqrt()
    return dict(
        boundary=float(boundary),
        interior=float(interior),
        ratio=float(boundary / interior),
        midpoint=float(midpoint),
        vs_midpoint=float(boundary / midpoint),
        median=float(ratios.median()),
        p95=float(ratios.quantile(0.95)),
        phases=average.sqrt().tolist(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    output = ROOT / "window_edges"
    output.mkdir(exist_ok=True, parents=True)
    reference = read(SOURCE)
    print("model, stride, then boundary / interior at 32, 64, 128 and 256 pixels")
    for name in args.models:
        folder = (
            ROOT / name / "images" if name.startswith("initial_window_") else image_folder(name)
        )
        residual = read(folder) - reference
        records = {}
        for scale in (1, 8):
            values = residual if scale == 1 else functional.avg_pool2d(residual, scale)
            records[scale] = {size: measure(values, scale, size) for size in (32, 64, 128, 256)}
            print(
                name,
                scale,
                *(round(row["ratio"], 4) for row in records[scale].values()),
                flush=True,
            )
        (output / f"{name}.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
