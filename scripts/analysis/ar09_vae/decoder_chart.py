"""Plot phase profiles before and after the decoder regularizer, including unchanged support masks."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from decoder_pilot import OUTPUT
from decoder_transfer import PHOTOS, SAMPLES, fixed_counts, folder, write_json
from generation import IMAGE, INK, MUTED, PAPER

STYLES = {
    "clean": ("Ordinary decoder tune", "#40556C"),
    "half": ("Half strength", "#008675"),
    "excess": ("Full strength", "#C95625"),
}
MODELS = {"0130": "Scratch WiT", "0131": "WiT with KVAE supervision"}


def count_steps(reference: torch.Tensor, candidate: torch.Tensor) -> np.ndarray:
    """Get [N,8,4] counts from [N,128,128,3] byte RGB on the ordinary tune's smooth segments."""
    counts = []
    for base, rgb in zip(reference.split(64), candidate.split(64), strict=True):
        clean, changed = base.float(), rgb.float()
        row = [fixed_counts(clean, changed, offset) for offset in range(-4, 5)]
        row[0] = (row[0] + row[-1]) * 0.5
        counts.append(torch.stack(row[:-1], dim=1))
    return torch.cat(counts).roll(4, dims=1).numpy()


def gather(name: str, seed: int) -> dict:
    root = OUTPUT / name
    directory = folder(seed)
    paired = json.loads((root / f"paired_{seed}.json").read_text())
    reference = torch.from_numpy(np.load(directory / f"{name}-clean.npy"))
    assert reference.shape == (SAMPLES, 128, 128, 3)
    records = {}
    draws = None
    influence = None
    for mode in STYLES:
        record = json.loads((root / f"{mode}_{seed}.json").read_text())
        stats = record["stats"]
        native = stats["native"]
        if draws is None:
            draws = record["draws"]
        assert draws == record["draws"] and native["photos"] == PHOTOS
        rgb = torch.from_numpy(np.load(directory / f"{name}-{mode}.npy"))
        counts = count_steps(reference, rgb)
        total = counts.sum(0)
        np.testing.assert_array_equal(total[[0, 4]], paired[mode]["fixed"]["counts"])
        rate = total[:, 1] / total[:, 0]
        broad_rate = total[:, 2] / total[:, 0]
        pooled_rate = total[:, 1].sum() / total[:, 0].sum()
        terms = (counts[:, :, 1].sum(1) - pooled_rate * counts[:, :, 0].sum(1)) / counts[
            :, :, 0
        ].sum(1).mean()
        if influence is None:
            influence = terms
        error = float(100 * (terms - influence).std(ddof=1) / SAMPLES**0.5)
        records[mode] = dict(
            smooth=(100 * rate).tolist(),
            large=(100 * broad_rate).tolist(),
            overall=100 * pooled_rate,
            delta_se=error,
            gradient=stats["generated"]["phase_rms"],
            noise=native["10"]["phases"],
            clean_psnr=native["0"]["psnr"],
        )
        print(
            name,
            mode,
            "all-phase percent and paired se",
            round(100 * pooled_rate, 4),
            round(error, 4),
            "by phase",
            np.round(100 * rate, 3).tolist(),
            flush=True,
        )
    write_json(root / f"phase_response_{seed}.json", records)
    return records


def chart(data: dict, seed: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.85), dpi=140, facecolor=PAPER)
    fig.subplots_adjust(left=0.085, right=0.972, top=0.712, bottom=0.168, wspace=0.265, hspace=0.41)
    fig.text(
        0.055,
        0.923,
        "Does the penalty remove color steps or shift them?",
        weight="bold",
        fontsize=21,
        color=INK,
    )
    fig.text(
        0.055,
        0.868,
        "Paired decoder tunes   /   640 generated images per VAE with the same codes   /   8 Axis photos at 1024² with shared 10% noise",
        fontsize=12,
        color=MUTED,
    )
    titles = [
        "Color steps on fixed smooth segments",
        "All generated gradients",
        "Gradients in the noise response",
    ]
    keys = ["smooth", "gradient", "noise"]
    labels = ["Step rate (%)", "RMS (byte levels)", "RMS (byte levels)"]
    for row, (name, subtitle) in enumerate(MODELS.items()):
        for i, axis in enumerate(axes[row]):
            if row == 0:
                axis.set_title(
                    titles[i], weight="bold", color=INK, loc="left", pad=16, fontsize=12.8
                )
            if i == 0:
                axis.text(
                    0,
                    1.035,
                    f"{name}   {subtitle}",
                    ha="left",
                    color=INK,
                    fontsize=10.4,
                    fontweight="bold",
                    transform=axis.transAxes,
                )
            axis.set_xticks(range(8), ["0", "1", "2", "3", "4", "5", "6", "7"])
            axis.set_xlim(-0.35, 7.35)
            axis.axvspan(-0.35, 0.35, color="#E0EAF5")
            axis.axvline(4, ls="--", color="#97ACBD", lw=1.1)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#E4EAF0")
            axis.set_ylabel(labels[i], fontsize=10.3, labelpad=7, color=MUTED)
            axis.tick_params(colors=MUTED)
            if row == 1:
                axis.set_xlabel("Pixel coordinate modulo 8", fontsize=10.3, labelpad=7, color=MUTED)
            for spine in axis.spines.values():
                spine.set_color("#D6E1EB")
            for mode, (label, color) in STYLES.items():
                values = data[name][mode][keys[i]]
                axis.plot(
                    range(8),
                    values,
                    lw=2.1,
                    marker="o",
                    mec="white",
                    mew=0.7,
                    color=color,
                    label=label,
                )
            axis.margins(y=0.16)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.05, 0.846),
        ncol=3,
        fontsize=11.6,
        frameon=False,
        labelcolor=INK,
    )
    fig.text(
        0.055,
        0.041,
        "0   /   Latent cell boundary       4   /   Midpoint       Color steps average at least 4 byte levels over 8 pixels. The noise response uses noisy minus clean decodes.",
        color=MUTED,
        fontsize=10.6,
    )
    path = IMAGE / f"decoder-phase-seed{seed}.png"
    fig.savefig(path)
    plt.close(fig)
    print(path, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    data = {
        name: json.loads((OUTPUT / name / f"phase_response_{args.seed}.json").read_text())
        if args.plot_only
        else gather(name, args.seed)
        for name in MODELS
    }
    chart(data, args.seed)


if __name__ == "__main__":
    main()
