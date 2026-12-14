"""Measure detail transfer around one cycle per latent cell on Axis 0841 and test gratings."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from detail import BASE, SOURCE
from noise import decode, encode, model_for

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "pitch"
PHASES = 4
PERIOD = 2048
OFFSETS = (-16, -12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 16)
SIZE = 512
CORE = 256
LUMA = (0.2126, 0.7152, 0.0722)


def circuit(name: str) -> dict:
    """Compare the fundamental of vertical traces on the CPU roundtrip with the source."""

    def crop(folder: Path) -> np.ndarray:
        with Image.open(folder / "0841.png") as image:
            return np.asarray(image.convert("RGB"), dtype=np.float64)[32:288, 374:630]

    def amplitudes(rgb: np.ndarray) -> np.ndarray:
        luma = rgb @ np.array(LUMA)
        signal = (luma - luma.mean(1, keepdims=True)) * np.hanning(256)
        return np.fft.rfft(signal, PERIOD, axis=1)

    original = crop(SOURCE)
    generated = crop(BASE / name)
    source = amplitudes(original)
    result = amplitudes(generated)
    peak = int(np.abs(source).mean(0)[40:].argmax() + 40)
    band = slice(peak - 12, peak + 13)
    power = float(np.square(np.abs(source[:, band])).sum())
    return dict(
        bin=peak,
        frequency=peak / PERIOD,
        pixels_per_cycle=PERIOD / peak,
        gain=float((source[:, band].conj() * result[:, band]).real.sum() / power),
        relative_error=float(np.square(np.abs(source[:, band] - result[:, band])).sum() / power),
        crop_psnr=float(-10 * np.log10(np.square((original - generated) / 255).mean())),
    )


def patterns() -> tuple[torch.Tensor, torch.Tensor]:
    """CPU vertical gratings [N,3,512,512] in [0.25,0.75] and [N,512,3] bases."""
    frequencies = torch.tensor(OFFSETS, dtype=torch.float64) / PERIOD + 1 / 8
    phase = torch.arange(PHASES, dtype=torch.float64) * torch.pi / PHASES
    coordinates = torch.arange(SIZE, dtype=torch.float64) - SIZE // 2
    angles = (
        2 * torch.pi * coordinates[None, None, :] * frequencies[:, None, None]
        + phase[None, :, None]
    ).flatten(0, 1)
    basis = torch.stack((torch.ones_like(angles), angles.cos(), angles.sin()), -1)
    batch = (0.5 + 0.25 * angles.cos()).float()[:, None, None, :].expand(-1, 3, SIZE, -1)
    return batch, basis


def analyze(decoded: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Floating [N,3,512,512] RGB in [0,1] and [N,512,3] bases to [N,3] transfer metrics."""
    margin = (SIZE - CORE) // 2
    target = basis[:, margin:-margin]
    lum = decoded[:, :, margin:-margin, margin:-margin].movedim(1, -1) @ decoded.new_tensor(LUMA)
    centered = lum.double().mean(1)
    projection = torch.linalg.solve(
        target.transpose(1, 2) @ target, target.transpose(1, 2) @ centered[:, :, None]
    )
    amplitude = projection[:, 1:, 0].norm(dim=1) / 0.25
    in_phase = projection[:, 1, 0] / 0.25
    leftover = (
        (lum.double() - (target @ projection)[:, :, 0][:, None, :]).square().mean((1, 2)).sqrt()
    )
    return torch.stack((amplitude, in_phase, leftover / (0.25 / np.sqrt(2))), dim=1)


@torch.inference_mode()
def measure(name: str) -> None:
    assert not torch.cuda.is_available()
    model = model_for(name, "cpu")
    batch, basis = patterns()
    control = analyze(batch, basis)
    torch.testing.assert_close(
        control, control.new_tensor([1, 1, 0]).expand_as(control), atol=1.0e-6, rtol=0.0
    )
    trials = []
    for i, chunk in enumerate(batch.split(2)):
        images = chunk.contiguous(memory_format=torch.channels_last)
        output = decode(model, encode(model, images))
        trials.append(analyze(output, basis[2 * i : 2 * i + len(chunk)]))
    values = torch.cat(trials).reshape(len(OFFSETS), PHASES, 3)
    assert torch.isfinite(values).all()
    result = dict(offsets=OFFSETS, period=PERIOD, values=values.tolist())
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(name, values.mean(1)[:, 1].numpy().round(3), flush=True)


def plot(names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=160, facecolor="#f5f8fb")
    fig.subplots_adjust(left=0.095, right=0.96, top=0.75, bottom=0.18)
    fig.text(
        0.055,
        0.91,
        "Contrast near the eight-pixel period",
        fontsize=21,
        weight="bold",
        color="#162C46",
    )
    fig.text(
        0.055,
        0.857,
        "CPU float32     /     512² vertical gratings     /     central 256²     /     four starting phases per spacing",
        fontsize=11.5,
        color="#49617B",
    )
    palette = ["#274e91", "#ad3054", "#02816d", "#679432", "#c8790f", "#7258ac"]
    positions = PERIOD / (PERIOD / 8 + np.array(OFFSETS))
    for name, color in zip(names, palette, strict=False):
        data = json.loads((OUTPUT / f"{name}.json").read_text())
        assert tuple(data["offsets"]) == OFFSETS and data["period"] == PERIOD
        series = np.array(data["values"]).mean(1)[:, 1]
        ax.plot(
            positions,
            series,
            color=color,
            marker="o",
            ms=4,
            lw=2,
            label={"flux2": "FLUX.2", "kvae": "KVAE 3.0"}.get(name, name),
        )
    estimate = circuit("flux2")
    ax.axvline(estimate["pixels_per_cycle"], lw=1, ls="--", color="#36465c")
    ax.text(estimate["pixels_per_cycle"] + 0.013, 0.105, "Axis 0841", color="#36465c")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), frameon=False, ncol=len(names))
    ax.set_xlabel("Pixels per cycle", color="#162C46")
    ax.set_ylabel("In-phase contrast relative to input", color="#162C46")
    ax.tick_params(colors="#49617B")
    for spine in ax.spines.values():
        spine.set_edgecolor("#d1dfea")
    ax.grid(color="#e0e9f1")
    fig.text(
        0.055,
        0.043,
        "Input varies from 0.25 to 0.75. The dashed line marks the dominant frequency of the circuit traces. Only the gratings enter the curves.",
        fontsize=9.6,
        color="#49617B",
    )
    destination = DEV_DIRECTORY / "ar09_vae" / "images" / ("pitch-" + "-".join(names) + ".png")
    destination.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(destination)
    plt.close(fig)
    print(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--circuit", nargs="+")
    parser.add_argument("--plot", nargs="+")
    options = parser.parse_args()
    if options.model:
        measure(options.model)
    if options.circuit:
        rows = {name: circuit(name) for name in options.circuit}
        OUTPUT.mkdir(exist_ok=True, parents=True)
        (OUTPUT / "circuit.json").write_text(json.dumps(rows, indent=2))
        for name, row in rows.items():
            print(name, *(round(value, 5) for value in row.values()))
    if options.plot:
        plot(options.plot)


if __name__ == "__main__":
    main()
