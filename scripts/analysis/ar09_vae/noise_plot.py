"""Plot the two noise conventions and tail color errors from a matched GPU test."""

import argparse
import json

import matplotlib
import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=["flux2", "qwen", "0003", "0018", "0022"])
    args = parser.parse_args()
    root = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "noise"
    folder = root / "4klsdb_1024_256_24_cuda"
    rows = [
        json.loads((folder / model / "metrics.json").read_text())["results"]
        for model in args.models
    ]
    labels = {
        "flux2": "FLUX.2",
        "qwen": "Qwen-Image 2.1",
        "0003": "0003 · learned",
        "0018": "0018 · DCT",
        "0022": "0022 · dual path",
    }
    colors = [
        "#163b54",
        "#b64b2a",
        "#007867",
        "#695ba7",
        "#287fba",
        "#a35491",
        "#687338",
        "#934839",
    ]
    fig = plt.figure(figsize=(14, 7), facecolor="#fbfbfa")
    fig.text(
        0.055,
        0.923,
        "What changes when the noise scale varies by channel?",
        fontsize=21,
        weight="bold",
        color="#132f3d",
    )
    fig.text(
        0.055,
        0.865,
        "4KLSDB  ·  24 images at 1024 px  ·  RGB compared with each model’s clean decode  ·  Higher PSNR is better",
        fontsize=13,
        color="#3d5663",
    )
    panels = [fig.add_axes((x, 0.235, 0.385, 0.48)) for x in [0.075, 0.57]]
    for panel, mode, title in zip(
        panels,
        ["mean", "channel"],
        ["One scale for all channels", "Separate scale per channel"],
        strict=True,
    ):
        panel.set_title(title, loc="left", pad=16, fontsize=15, weight="bold", color="#132f3d")
        panel.set_facecolor("none")
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#d6dddf")
        panel.spines[:].set_visible(False)
        panel.set_xticks(range(4), ["2%", "5%", "10%", "20%"])
        panel.set_ylabel("PSNR (dB)", fontsize=12, color="#324550")
        panel.set_ylim(20, 57)
        panel.tick_params(axis="both", length=0, pad=7, labelsize=12, labelcolor="#324550")
        for i, (name, record) in enumerate(zip(args.models, rows, strict=True)):
            values = [record[f"{mode}_{fraction}"]["mean_psnr"] for fraction in (2, 5, 10, 20)]
            panel.plot(
                np.arange(4),
                values,
                linewidth=2,
                marker="osD^vP<X"[i],
                markersize=7,
                label=labels.get(name, name),
                color=colors[i],
                linestyle="--" if name in {"flux2", "qwen"} else "-",
            )
    fig.legend(
        *panels[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=min(6, len(rows)),
        frameon=False,
        fontsize=12,
    )
    fig.text(
        0.5,
        0.042,
        "Noise is a fraction of latent standard deviation. Per-channel scaling can change the total noise power.",
        ha="center",
        fontsize=12,
        color="#3d5663",
    )
    fig.savefig(root / "noise_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
