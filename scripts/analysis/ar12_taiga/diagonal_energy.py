"""A fixed inference diagnostic for excessive diagonal high-frequency energy in smooth areas."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from generated_detail import gradients, patches, rms, smooth

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "generated"


def components(rgb: Tensor) -> tuple[Tensor, Tensor]:
    """Find the diagonal component and a common local attenuation for unit NCHW RGB.

    args:
        rgb: [B,3,H,W] float32 after decoding and clipping, in [0,1].
    returns:
        detail: [B,3,H,W] signed response of the separable three-tap high-pass.
        amount: [B,1,H,W] estimated fraction of its energy above a white-noise spectrum.
    """
    pad = functional.pad(rgb, (1, 1, 1, 1), mode="replicate")
    left = pad[:, :, :, :-2]
    middle = pad[:, :, :, 1:-1]
    right = pad[:, :, :, 2:]
    side = 0.25 * (left + right)
    half = 0.5 * middle
    low, high = half + side, half - side
    detail = 0.5 * high[:, :, 1:-1] - 0.25 * (high[:, :, :-2] + high[:, :, 2:])
    blur = 0.5 * low[:, :, 1:-1] + 0.25 * (low[:, :, :-2] + low[:, :, 2:])
    signals = torch.cat(
        (detail.square().mean(1, keepdim=True), (rgb - blur).square().mean(1, keepdim=True)), 1
    )
    diagonal, total = functional.avg_pool2d(signals, 7, 1, 3, count_include_pad=False).chunk(2, 1)
    amount = ((41 * diagonal - 9 * total) / (32 * diagonal).clamp_min(1.0e-12)).clamp(0, 1)
    return detail, amount


def suppress(rgb: Tensor) -> Tensor:
    """Return clipped FP32 [B,3,H,W] unit RGB with the excess diagonal component attenuated.

    Input is clipped float32 [B,3,H,W] unit RGB. Four pixels of surrounding support
    suffice for output tiling. Horizontal and vertical axis-aligned edges are unchanged.
    """
    detail, amount = components(rgb)
    return (rgb - detail * amount).clamp(0, 1)


def fine_detail(rgb: Tensor) -> tuple[Tensor, Tensor]:
    """Estimate excess fine detail in low-contrast content without using a reference image.

    args:
        rgb: [B,3,H,W] float32 after decoding and clipping, in [0,1].
    returns:
        detail: [B,3,H,W] signed residual of a 3×3 binomial low-pass.
        amount: [B,1,H,W] local attenuation in [0,0.5].
    """
    pad = functional.pad(rgb, (1, 1, 1, 1), mode="replicate")
    rows = 0.25 * (pad[:, :, :, :-2] + pad[:, :, :, 2:]) + 0.5 * pad[:, :, :, 1:-1]
    base = 0.25 * (rows[:, :, :-2] + rows[:, :, 2:]) + 0.5 * rows[:, :, 1:-1]
    medium = base - functional.avg_pool2d(base, 5, 1, 2, count_include_pad=False)
    detail = rgb - base
    power = torch.cat(
        (detail.square().mean(1, keepdim=True), medium.square().mean(1, keepdim=True)), 1
    )
    high, mid = functional.avg_pool2d(power, 7, 1, 3, count_include_pad=False).chunk(2, 1)
    amount = 0.5 * ((high - mid) / (high + (1 / 255) ** 2)).clamp_min(0)
    return detail, amount


def limit_grain(rgb: Tensor) -> Tensor:
    """Diagnostic with six pixels of support for clipped float32 [B,3,H,W] RGB in [0,1].

    Returns float32 [B,3,H,W] in [0,1]. Keep the unmodified output for the primary metrics.
    """
    detail, amount = fine_detail(rgb)
    return rgb - detail * amount


def spectrum(cells: np.ndarray) -> list[float]:
    """Variance of grayscale in [N,16,16,3] byte cells within radial frequency bands."""
    signal = cells.mean(-1)
    win = np.outer(np.hanning(16), np.hanning(16))
    values = signal - signal.mean((1, 2), keepdims=True)
    power = np.abs(np.fft.fft2(values * win)) ** 2
    spectrum = power.mean(0) / (256 * np.square(win).sum())
    fx, fy = np.meshgrid(np.fft.fftfreq(16), np.fft.fftfreq(16))
    return np.histogram(np.hypot(fx, fy), np.arange(7) / 8, weights=spectrum)[0].tolist()


def diagnostics(rgb: Tensor, mask: np.ndarray) -> dict:
    """Measure the effect on aligned cells of a [1,3,H,W] float32 unit RGB image."""
    detail, amount = components(rgb)
    stats = dict(gain=float(amount.mean()), active=float((amount > 0).float().mean()))
    for kind, x in (
        ("original", rgb),
        ("adaptive", rgb - detail * amount),
        ("fixed", rgb - detail),
        ("limited", limit_grain(rgb)),
    ):
        data = x.clamp(0, 1)
        cells = patches(data[0].mul(255).round().movedim(0, 2).numpy())
        energy = gradients(cells)
        change = (data - rgb) * 255
        stats[kind] = dict(
            smooth=rms(energy[mask]),
            bands=spectrum(cells[mask]),
            textured=rms(energy[~mask]),
            mae=float(change.abs().mean()),
            peak=float(change.abs().max()),
            bias=float(change.mean((2, 3)).abs().mean()),
        )
    return stats


def image(folder: Path, name: str, sha: str) -> Tensor:
    """Read a verified lossless RGB PNG to [1,3,H,W] float32 in [0,1]."""
    data = (folder / (name + ".png")).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(folder)
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return torch.from_numpy(pixels[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255


@torch.inference_mode()
def evaluate(source: str, stage: str, scenes: list[str], effort: str) -> list[dict]:
    """Measure a predeclared frequency test on matching generated and control regions."""
    rows = []
    for name in scenes:
        folder = ROOT / stage / source / name
        review = json.loads((folder / "review.json").read_bytes())

        def load(key: str) -> Tensor:
            """Read one [1,3,H,W] unit-range RGB frame."""
            return image(folder, key, review["files"][key])

        a, b = load("stock"), load("stock_mean")
        mask = smooth(*(patches(x[0].mul(255).round().movedim(0, 2).numpy()) for x in (a, b)))
        if not mask.any() or mask.all():
            raise ValueError("Need smooth and textured areas")
        row = dict(
            source=source,
            stage=stage,
            name=name,
            cells=int(mask.sum()),
            settings=review["settings"],
        )
        for key, x in (
            ("stock", a),
            ("stock_mean", b),
            (effort, load(effort)),
            (effort + "_mean", load(effort + "_mean")),
        ):
            row[key] = stats = diagnostics(x, mask)
            print(
                source,
                name,
                key,
                *(
                    round(stats[m]["smooth"], 3)
                    for m in ("original", "adaptive", "fixed", "limited")
                ),
                round(stats["limited"]["mae"], 4),
                round(stats["gain"], 3),
                flush=True,
            )
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("flux", "h3"))
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--scenes", nargs="+", default=["portrait", "type", "neon", "fog"])
    parser.add_argument("--effort", choices=("high", "medium", "low"), default="high")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    stage = "preview" if args.preview else "selected"
    rows = evaluate(args.source, stage, args.scenes, args.effort)
    if args.write:
        folder = ROOT / "frequency"
        folder.mkdir(exist_ok=True)
        file = folder / f"{args.source}_{stage}_{args.effort}.json"
        file.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
