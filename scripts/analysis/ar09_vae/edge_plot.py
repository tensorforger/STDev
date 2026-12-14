"""Visual summary of edge sensitivity and a paired input contrast test on CPU."""

import json

import matplotlib
import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    root = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "noise" / "edges"
    fig = plt.figure(figsize=(14, 6.6), facecolor="#fbfbfa")
    fig.text(
        0.055,
        0.905,
        "Where latent noise reaches the image",
        fontsize=23,
        weight="bold",
        color="#132f3d",
    )
    fig.text(
        0.055,
        0.83,
        "24 photos from 4KLSDB    ·    256 px    ·    10% noise per channel    ·    CPU float32    ·    Same noise draw at every contrast",
        fontsize=12,
        color="#324550",
    )
    a, b = [fig.add_axes((x, 0.235, 0.355, 0.45)) for x in [0.095, 0.59]]
    for panel, title, limit, ticks in [
        (a, "Output noise at different contrasts", 3.3, np.arange(4)),
        (b, "Noise ratio in detailed and flat areas", 3.3, np.arange(4)),
    ]:
        panel.set_title(title, loc="left", pad=16, fontsize=15, weight="bold", color="#132f3d")
        panel.set_facecolor("none")
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#d6dddf")
        panel.spines[:].set_visible(False)
        panel.set_ylim(0, limit)
        panel.set_yticks(ticks)
        panel.tick_params(axis="both", length=0, pad=7, labelsize=11, labelcolor="#324550")
    a.set_xticks([0, 25, 100], ["Gray", "25%", "Original"])
    a.set_ylabel("RGB change, RMS on 0–255 scale", labelpad=9, fontsize=11)
    b.set_xticks(range(5), ["Latents", "Trunk", "1/4 res.", "1/2 res.", "RGB"])
    b.set_ylabel("RMS in detailed cells / RMS in flat cells", labelpad=9, fontsize=11)
    b.axhline(1, ls="--", color="#879ca5")
    for model, label, color, marker, keys in [
        (
            "flux2",
            "FLUX.2 full",
            "#1a5574",
            "o",
            ["latents", "mid_attention", "up_0", "up_1", "RGB"],
        ),
        (
            "0003",
            "AR09 0003",
            "#ba4b2b",
            "D",
            ["latents", "1_Sequential", "4_Residual", "7_Residual", "RGB"],
        ),
    ]:
        numbers = json.loads((root / f"{model}_crops.json").read_text())
        trace = json.loads((root / f"{model}_stages.json").read_text())
        heights = [numbers[f"contrast_{x}_noise_10"]["rms"] for x in [0.0, 0.25, 1.0]]
        ratios = [trace[k]["edge_vs_flat"] for k in keys]
        style = dict(label=label, color=color, linewidth=2.6, marker=marker, markersize=7)
        a.plot([0, 25, 100], heights, **style)
        b.plot(range(5), ratios, **style)
        for panel, x, y in [
            (a, 0, heights[0]),
            (a, 25, heights[1]),
            (a, 100, heights[2]),
            (b, 4, ratios[4]),
        ]:
            sign = 1 if model == "flux2" else -1
            panel.text(
                x,
                y + 0.235 * sign,
                f"{y:.2f}",
                fontsize=11,
                color=color,
                weight="bold",
                ha="center",
                va="center",
            )
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.075),
        frameon=False,
        fontsize=12,
    )
    fig.text(
        0.5,
        0.034,
        "Each perturbed decode is compared with its own clean output. A ratio of 1 means equally strong noise in both regions.",
        ha="center",
        fontsize=11,
        color="#3d5663",
    )
    fig.savefig(root / "edge-response.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
