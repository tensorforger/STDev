"""Measure contrast transfer through a VAE at and around its stride harmonics."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import decode, encode, model_for

PATH = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "contrast"
SIZE = 256
CORE = 128
AMPLITUDE = 0.25
BINS = (
    4,
    7,
    8,
    9,
    12,
    14,
    15,
    16,
    17,
    18,
    20,
    24,
    28,
    30,
    31,
    32,
    33,
    34,
    36,
    40,
    44,
    47,
    48,
    49,
    52,
    56,
    60,
    62,
    63,
)
EXTRA = (8, 16, 32, 48)


def signals() -> tuple[list[dict], torch.Tensor, torch.Tensor]:
    """Build RGB gratings [N,3,256,256] in [0.25,0.75] and quadrature pairs [N,2,256,256]."""
    axis = torch.arange(SIZE, dtype=torch.float64) - SIZE // 2
    metadata = []
    bases = []
    for index in BINS:
        for direction in ("x", "y"):
            coordinate = axis[None, :] if direction == "x" else axis[:, None]
            for phase in range(4 if index in EXTRA else 1):
                angle = 2 * torch.pi * index / CORE * coordinate + phase * torch.pi / 4
                bases.append(torch.stack([angle.cos(), angle.sin()]).expand(2, SIZE, SIZE).float())
                metadata.append(dict(bin=index, direction=direction, phase=phase))
    basis = torch.stack(bases)
    values = (
        (0.5 + AMPLITUDE * basis[:, :1])
        .expand(-1, 3, -1, -1)
        .contiguous(memory_format=torch.channels_last)
    )
    return metadata, values, basis


def analyze(rgb: torch.Tensor, basis: torch.Tensor) -> list[dict]:
    """Project [N,3,256,256] RGB on [0,1] onto known [N,2,256,256] sine and cosine components."""
    margin = (SIZE - CORE) // 2
    rgb = rgb[..., margin:-margin, margin:-margin]
    basis = basis[..., margin:-margin, margin:-margin]
    y = (rgb * torch.tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(1, keepdim=True)
    y = (y - y.mean((2, 3), keepdim=True)) / AMPLITUDE
    weights = 2 * (y * basis).mean((2, 3))
    residual = y - (basis * weights[:, :, None, None]).sum(1, keepdim=True)
    extra = (2 * residual.square().mean((1, 2, 3))).sqrt()
    return [
        dict(
            gain=float(weight.norm()),
            in_phase=float(weight[0]),
            quadrature=float(weight[1]),
            residual=float(error),
        )
        for weight, error in zip(weights, extra, strict=True)
    ]


@torch.inference_mode()
def measure(name: str) -> None:
    assert not torch.cuda.is_available()
    metadata, images, basis = signals()
    reference = analyze(images, basis)
    assert max(abs(1 - row["in_phase"]) + row["residual"] for row in reference) < 1e-5
    model = model_for(name, "cpu")
    assert all(t.device.type == "cpu" for t in model.parameters())
    output = []
    for batch in images.split(2):
        codes = encode(model, batch)
        assert tuple(codes.shape[1:]) == (32, 32, 32)
        result = decode(model, codes)
        assert (
            torch.isfinite(result).all()
            and result.dtype == torch.float32
            and result.device.type == "cpu"
        )
        output.append(result)
    rows = [
        dict(**meta, **desc)
        for meta, desc in zip(metadata, analyze(torch.cat(output), basis), strict=True)
    ]
    PATH.mkdir(exist_ok=True, parents=True)
    (PATH / f"{name}.json").write_text(json.dumps(rows, indent=2))
    print(name, "cycles/128   min   mean   max   off-frequency RMS", flush=True)
    for index in (7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49):
        selected = [x for x in rows if x["bin"] == index]
        gains = [x["gain"] for x in selected]
        print(
            index,
            *[
                round(x, 4)
                for x in [
                    min(gains),
                    np.mean(gains),
                    max(gains),
                    np.mean([r["residual"] for r in selected]),
                ]
            ],
            flush=True,
        )


def plot(names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 1, figsize=(12, 7.6), height_ratios=[2.6, 1], sharex=True, dpi=160, facecolor="#f5f8fb"
    )
    fig.subplots_adjust(left=0.085, right=0.975, top=0.775, bottom=0.169, hspace=0.10)
    ink = "#162c46"
    muted = "#49617b"
    fig.text(
        0.055, 0.929, "Contrast transfer on regular patterns", color=ink, weight="bold", fontsize=20
    )
    fig.text(
        0.055,
        0.881,
        "CPU float32   /   256² grayscale sinusoids   /   Posterior means   /   Horizontal and vertical detail",
        fontsize=11.4,
        color=muted,
    )
    colors = ["#193d7d", "#dd7326", "#007d71", "#853e99", "#b52d50", "#497fbb"]
    assert len(names) <= len(colors)
    for ax in axes:
        ax.set_xlim(0, 0.5)
        ax.tick_params(length=0, pad=7, labelcolor=muted)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y", color="#dce4ec")
        for f in (0.125, 0.25, 0.375):
            ax.axvline(f, color="#98abc1", ls="--", lw=1)
    axes[0].axhline(1, color="#98abc1", lw=0.8)
    for name, color in zip(names, colors, strict=False):
        rows = json.loads((PATH / f"{name}.json").read_text())
        for ax, metric in zip(axes, ("gain", "residual"), strict=True):
            groups = [[r[metric] for r in rows if r["bin"] == i] for i in BINS]
            means = [np.mean(g) for g in groups]
            label = "FLUX.2 full" if name == "flux2" else name
            ax.plot(
                np.array(BINS) / CORE, means, lw=2, marker="o", ms=3.0, label=label, color=color
            )
    axes[0].legend(
        frameon=False, ncol=len(names), loc="lower left", bbox_to_anchor=(0, 1.005), borderaxespad=0
    )
    axes[0].set_ylabel("Recovered amplitude", color=ink)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel("Other frequencies", color=ink)
    axes[1].set_ylim(bottom=0)
    axes[1].set_xticks(np.arange(9) / 16)
    axes[1].set_xlabel("Spatial frequency in cycles per pixel", color=ink)
    fig.text(
        0.055,
        0.056,
        "Signals span 0.25 to 0.75. Both panels divide by the input amplitude or RMS. Dashed lines mark harmonics of 1/8.",
        fontsize=10,
        color=muted,
    )
    fig.text(
        0.055,
        0.027,
        "Measurements use the center 128². At 1/16, 1/8, 1/4 and 3/8 we average four phases per axis. Elsewhere we use cosine.",
        fontsize=10,
        color=muted,
    )
    path = DEV_DIRECTORY / "ar09_vae" / "images" / ("contrast-" + "-".join(names) + ".png")
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path)
    plt.close(fig)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--plot", nargs="+")
    args = parser.parse_args()
    if args.model:
        measure(args.model)
    if args.plot:
        plot(args.plot)


if __name__ == "__main__":
    main()
