"""Audit smooth segments on paired Steppe outputs and test sensitivity to smooth-region selection."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from color_steps import CONDITIONS, measure
from edges import line_scores
from steppe import ANALYSIS, EXPERIMENT, PILOT, SOURCE


def check() -> None:
    generator = torch.Generator().manual_seed(74)
    background = torch.randint(60, 190, (8, 3, 128, 128), generator=generator).float()
    smooth = torch.randint(-3, 4, background.shape, generator=generator).float() + 128
    shifted = smooth.clone()
    shifted[:, :, :, 8::16] += 5
    shifted[:, :, ::8, :] += 4
    for pixels in (smooth, shifted, background):
        before = pixels.clone()
        observed = measure(pixels / 255, smooth / 255)
        assert observed.shape == (len(pixels), 3, 2, 4) and torch.equal(pixels, before)
        converted = pixels.movedim(1, -1)
        reference = [line_scores(converted, phase) for phase in (0, 4, -4)]
        expected = torch.stack([reference[0], (reference[1] + reference[2]) * 0.5], dim=1)
        torch.testing.assert_close(observed[:, 1, :, :3], expected[:, :, :3], atol=0, rtol=0)
        torch.testing.assert_close(observed[:, 1, :, 3], expected[:, :, 3], rtol=1e-6, atol=1e-5)
        torch.testing.assert_close(observed[:, 0, :, 0], observed[:, 2, :, 0], atol=0, rtol=0)
        if pixels is smooth:
            torch.testing.assert_close(observed[:, 0], observed[:, 1], atol=0, rtol=0)
        torch.testing.assert_close(
            observed, measure(pixels.transpose(2, 3) / 255, smooth.transpose(2, 3) / 255)
        )
    image = torch.full((1, 3, 1024, 1024), 120.0)
    artificial = image.clone()
    artificial.view(1, 3, 1024, 64, 16)[:, :, :, :, :8] += 8
    score = measure(artificial / 255, image / 255)
    original, changed, fixed = score[0]
    assert original[0, 0] == 2 * 128 * 127 and original[:, 1:].sum() == 0
    assert changed[0, 2] == 128 * 127 and changed[1, 1] == 0 and torch.equal(changed, fixed)
    print(
        "Validated ordinary, independent and fixed masks. All",
        int(changed[0, 2]),
        "injected steps detected.",
    )


def pixels(folder: Path, index: int) -> torch.Tensor:
    """One saved RGB byte PNG to a [1,3,1024,1024] float tensor on [0,1]."""
    with Image.open(folder / f"{index:04d}.png") as file:
        return torch.from_numpy(np.array(file.convert("RGB"))).permute(2, 0, 1)[None].float() / 255


def audit(path: Path, count: int) -> torch.Tensor:
    """Verify saved predictions against the complete benchmark counters, returning [N,3,2,4] counts."""
    rows = []
    for index in range(min(count, 32)):
        rows.append(measure(pixels(path / "images", index), pixels(SOURCE, index)))
    subset = torch.cat(rows)
    data = json.loads((path / "per_image.json").read_text())
    if "color_steps" not in data:
        assert count == 16
        return subset
    assert data["step_masks"] == list(CONDITIONS)
    captured = torch.tensor(data["color_steps"], dtype=torch.float64)
    assert captured.shape == (count, 3, 2, 4)
    stored = captured[: len(subset)]
    torch.testing.assert_close(subset[..., :3], stored[..., :3], atol=0, rtol=0)
    unit = 2 * 8 * 8 * 3
    for tensor in (subset, stored):
        values = tensor[..., 3] * unit
        torch.testing.assert_close(values, values.round(), atol=0, rtol=5e-16)
    torch.testing.assert_close(
        (subset[..., 3] * unit).round(), (stored[..., 3] * unit).round(), atol=0, rtol=0
    )
    return captured


def estimate(all_counts: torch.Tensor) -> tuple[dict, np.ndarray]:
    """From [N,2,4] counts for one condition compute step percentages and per-image influences."""
    total = all_counts.sum(0)
    if not torch.all(total[:, 0] > 0):
        raise ValueError("No smooth regions")
    rates = total / total[:, :1]
    variable = (all_counts[:, :, 1] - rates[:, 1] * all_counts[:, :, 0]) / all_counts[:, :, 0].mean(
        0
    )
    difference = 100 * (variable[:, 0] - variable[:, 1]).numpy()
    summary = dict(
        boundary_n=float(total[0, 0]),
        midpoint_n=float(total[1, 0]),
        boundary=float(100 * rates[0, 1]),
        midpoint=float(100 * rates[1, 1]),
        excess=float(100 * (rates[0, 1] - rates[1, 1])),
        se=float(difference.std(ddof=1) / len(difference) ** 0.5),
        large_boundary=float(100 * rates[0, 2]),
        large_midpoint=float(100 * rates[1, 2]),
        rms_boundary=float(rates[0, 3].sqrt()),
        rms_midpoint=float(rates[1, 3].sqrt()),
    )
    return summary, difference


def summarize(models: list[str], smoke: bool) -> None:
    assert models[0] == "flux2"
    root = PILOT / "results" if smoke else EXPERIMENT
    table = []
    controls = {}
    for name in models:
        measured = audit(root / name / "benchmark", 16 if smoke else 1000)
        if name == "flux2":
            truth = measured[:, 0]
            table.append(
                dict(vae="original", mask="source", **estimate(truth)[0], delta=None, delta_se=None)
            )
        assert torch.equal(truth, measured[:, 0]) and torch.equal(
            measured[:, 0, :, 0], measured[:, 2, :, 0]
        )
        for i in (1, 2):
            data = measured[:, i]
            if not (data[:, :, 0].sum(0) > 0).all() and smoke:
                continue
            summary, influence = estimate(data)
            if name == "flux2":
                controls[i] = (summary, influence)
            ref, base = controls[i]
            row = dict(
                vae=name,
                mask=CONDITIONS[i],
                **summary,
                delta=summary["excess"] - ref["excess"],
                delta_se=float((influence - base).std(ddof=1) / len(influence) ** 0.5),
            )
            table.append(row)
    destination = (PILOT if smoke else ANALYSIS) / "steppe-color-steps.csv"
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print("VAE, mask, boundary, midpoint, excess, SE, delta, paired SE in points")
    for row in table:
        print(
            row["vae"],
            row["mask"],
            *(
                None if row[key] is None else round(row[key], 4)
                for key in ("boundary", "midpoint", "excess", "se", "delta", "delta_se")
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    if args.check:
        check()
    if args.models:
        summarize(args.models, args.smoke)
