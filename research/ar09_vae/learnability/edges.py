"""Look for infrequent coherent color steps near flat areas of generated images."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, VAE_NAMES, VALIDATION, pixels, write_json


def line_scores(images: torch.Tensor, phase: int) -> torch.Tensor:
    """RGB [N,128,128,3] byte values to per-image counts and step energies [N,4]."""
    output = []
    for axis in (1, 2):
        rgb = images.transpose(2, axis)
        edges = torch.arange(8 + phase, 121 + phase, 8)
        central = rgb[:, :, edges] - rgb[:, :, edges - 1]
        before = rgb[:, :, edges - 1] - rgb[:, :, edges - 2]
        after = rgb[:, :, edges + 1] - rgb[:, :, edges]
        shape = (len(images), 16, 8, len(edges), 3)
        context = ((before.square() + after.square()).reshape(shape).mean((2, 4)) * 0.5).sqrt()
        jump = central.reshape(shape).mean(2).square().mean(-1).sqrt()
        flat = context < 4
        large = flat & (jump >= 4)
        counts = torch.stack([flat, large, large & (jump >= 8), jump.square() * flat], dim=-1)
        output.append(counts.double().sum((1, 2)))
    return output[0] + output[1]


def measure(images: np.ndarray, positive_control: bool = False) -> dict:
    """Estimate coherent eight-pixel steps in [N,128,128,3] RGB byte images."""
    generator = torch.Generator().manual_seed(410)
    results = []
    for start in range(0, len(images), 128):
        batch = torch.from_numpy(np.array(images[start : start + 128], copy=True)).float()
        if positive_control:
            offsets = torch.randn((len(batch), 16, 16, 3), generator=generator) * 2
            batch = (
                (batch + offsets.repeat_interleave(8, dim=1).repeat_interleave(8, dim=2))
                .clamp(0, 255)
                .round()
            )
        boundary = line_scores(batch, 0)
        control = (line_scores(batch, 4) + line_scores(batch, -4)) / 2
        results.append(torch.stack([boundary, control]))
    summary = torch.cat(results, dim=1)
    totals = summary.sum(1)
    if (totals[:, 0] == 0).any():
        return dict(
            flat_candidates=int(totals[0, 0]),
            control_candidates=float(totals[1, 0]),
            excess=None,
            se=None,
            reason="No smooth segments in at least one group",
        )
    rates = totals / totals[:, :1]
    variable = (summary[:, :, 1] - rates[:, 1:2] * summary[:, :, 0]) / summary[:, :, 0].mean(
        1, keepdim=True
    )
    paired_se = float((variable[0] - variable[1]).std() / len(variable[0]) ** 0.5)
    return dict(
        boundary=float(rates[0, 1]),
        control=float(rates[1, 1]),
        excess=float(rates[0, 1] - rates[1, 1]),
        se=paired_se,
        boundary_8=float(rates[0, 2]),
        control_8=float(rates[1, 2]),
        rms_boundary=float(rates[0, 3].sqrt()),
        rms_control=float(rates[1, 3].sqrt()),
        flat_candidates=int(summary[0, :, 0].sum()),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    validation = pixels(VALIDATION)[0]
    scores = {"real": measure(validation), "artificial": measure(validation, True)}
    if not args.controls_only:
        for name in VAE_NAMES:
            images = np.load(RESULTS / name / "samples.npy", mmap_mode="r")
            assert images.shape == validation.shape
            scores[name] = measure(images)
        write_json(RESULTS / "edges.json", scores)
    for name, row in scores.items():
        print(
            name,
            *(
                round(row[key] * 100, 4)
                for key in ("boundary", "control", "excess", "se", "boundary_8", "control_8")
            ),
            row["flat_candidates"],
        )


if __name__ == "__main__":
    main()
