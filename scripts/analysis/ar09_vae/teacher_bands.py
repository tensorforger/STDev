"""Intervene on spatial components of a teacher's latent correction before a fixed student decoder."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).parent))
from noise import model_for
from teacher_context import INDICES, OUTPUT, center, load, training_images

TITLES = ("all", "mean", "coarse", "detail")
FRACTION = 0.1


def split(difference: torch.Tensor) -> dict[str, torch.Tensor]:
    """Partition a [N,32,32,32] raw correction into a spatial constant, pooled variation and 2×2 detail."""
    low = functional.interpolate(
        functional.avg_pool2d(difference, 2), scale_factor=2, mode="nearest"
    )
    mean = difference.mean((2, 3), keepdim=True).expand_as(difference)
    parts = dict(all=difference, mean=mean, coarse=low - mean, detail=difference - low)
    variance = sum(parts[key].square().mean() for key in TITLES[1:])
    torch.testing.assert_close(variance, difference.square().mean(), rtol=1e-6, atol=1e-9)
    return parts


def quality(predicted: torch.Tensor, original: torch.Tensor) -> dict[str, list[float]]:
    """Compare [N,3,256,256] CPU float RGB tensors, scaled to [0,1], clipping predictions."""
    residual = predicted.clamp(0, 1).double() - original.double()
    mse = residual.square().mean((1, 2, 3))
    return dict(
        psnr=(-10 * mse.log10()).tolist(),
        mse=mse.tolist(),
        mae=residual.abs().mean((1, 2, 3)).tolist(),
    )


@torch.inference_mode()
def measure(name: str, teacher: str) -> dict:
    model = model_for(name, "cpu")
    student = load(name, 256)
    guide = load(teacher, 256)
    images = (center(training_images(), 256) + 1) * 0.5

    def decode(latent: torch.Tensor) -> torch.Tensor:
        """Raw [N,32,32,32] posterior means to unclipped [N,3,256,256] images on the unit scale."""
        return torch.cat(
            [
                model.reconstruct(z.float().contiguous(memory_format=torch.channels_last)) * 0.5
                + 0.5
                for z in latent.split(4)
            ]
        )

    original = decode(student)
    report = dict(
        indices=INDICES.tolist(),
        student=name,
        teacher=teacher,
        fraction=FRACTION,
        reference=quality(original, images),
        parts={},
    )
    components = split(guide - student)
    for key in TITLES:
        correction = FRACTION * components[key]
        changed = decode(student + correction)
        effect = (changed.clamp(0, 1) - original.clamp(0, 1)).double()
        scores = quality(changed, images)
        code = correction.square().mean((1, 2, 3))
        pixels = effect.square().mean((1, 2, 3))
        scores.update(
            energy=float(code.mean() / ((guide - student) * FRACTION).square().mean()),
            code_mse=code.tolist(),
            pixel_mse=pixels.tolist(),
            pixel_rms_255=float(pixels.mean().sqrt() * 255),
            gain_255=float((pixels.mean() / code.mean()).sqrt() * 255),
        )
        report["parts"][key] = scores
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--teacher", choices=("flux2", "kvae"), required=True)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    print("student teacher part latent_energy_pct rgb_rms_255 gain_255 delta_psnr_db")
    for name in args.models:
        destination = OUTPUT / name / f"correction_{args.teacher}.json"
        if args.report_only:
            report = json.loads(destination.read_text())
        else:
            report = measure(name, args.teacher)
            destination.write_text(json.dumps(report, indent=2, allow_nan=False))
        for key, row in report["parts"].items():
            delta = float(np.mean(row["psnr"]) - np.mean(report["reference"]["psnr"]))
            print(
                name,
                args.teacher,
                key,
                *(
                    round(float(x), 4)
                    for x in [100 * row["energy"], row["pixel_rms_255"], row["gain_255"], delta]
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
