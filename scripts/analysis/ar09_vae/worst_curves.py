"""Plot the strongest RGB failures found by each iteration of the frozen VAE searches."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

from stdev.paths import DEV_DIRECTORY

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from worst_case import BASE, FREE, LABELS, MODELS

STYLES = {
    "flux2": ("#0d294c", "-"),
    "kvae": ("#892467", "-"),
    "0074": ("#2971c4", ":"),
    "0093": ("#2971c4", "-"),
    "0075": ("#2971c4", "--"),
    "0082": ("#df6925", "-"),
    "0089": ("#df6925", "--"),
    "0022": ("#06805c", ":"),
    "0031": ("#06805c", "-"),
    "qwen": ("#8e7c68", "-"),
}


def plot(tag: str, names: list[str]) -> None:
    data = {
        name: json.loads((BASE / tag / "sources" / name / "scores.json").read_text())
        for name in names
    }
    assert len({(d["steps"], d["size"], d["seed"]) for d in data.values()}) == 1
    n = data[names[0]]["steps"]
    figure, panels = plt.subplots(2, 2, figsize=(15.4, 10), dpi=140, facecolor="#f5f8fb")
    figure.subplots_adjust(
        left=0.075, right=0.963, bottom=0.107, top=0.79, hspace=0.36, wspace=0.19
    )
    figure.text(
        0.045,
        0.942,
        "How quickly does the search find high-error images?",
        fontsize=23,
        weight="bold",
        color="#132941",
    )
    figure.text(
        0.045,
        0.899,
        f"Best error through each step   /   {data[names[0]]['size']}² RGB   /   full-frame measurements during the optimization",
        fontsize=13,
        color="#455b70",
    )
    for axis, mode, title in zip(
        panels.flat,
        ("free", "repeat8", "portrait", "circuit"),
        (
            "Unrestricted RGB",
            "Repeating 8 × 8 tile",
            "Axis 0350   /   ±8 levels",
            "Axis 0841   /   ±8 levels",
        ),
        strict=True,
    ):
        for name in names:
            rows = data[name]["results"]
            keys = FREE if mode == "free" else (mode,)
            best = np.maximum.accumulate(
                np.max(np.array([rows[key]["trace"] for key in keys]), axis=0)
            )
            assert abs(best[-1] - max(rows[key]["mse"] for key in keys)) < 2e-7
            color, style = STYLES[name]
            curve = best if mode in ("free", "repeat8") else 255 * np.sqrt(best)
            axis.plot(
                np.arange(n + 1),
                curve,
                color=color,
                ls=style,
                lw=2.1,
                label=LABELS.get(name, name),
                alpha=0.96,
            )
        axis.set_ylabel(
            "MSE" if mode in ("free", "repeat8") else "RGB RMS (byte levels)", color="#455b70"
        )
        axis.set_xticks(np.arange(0, n + 1, n // 6))
        axis.set_xlim(0, n)
        axis.set_ylim(0, None)
        axis.tick_params(length=0, pad=6, colors="#233a53", labelsize=10)
        axis.set_axisbelow(True)
        axis.grid(color="#e1e9ee")
        axis.set_title(title, loc="left", pad=12, color="#132941", weight="bold", fontsize=14)
        for spine in axis.spines.values():
            spine.set_visible(False)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        ncol=len(names),
        loc="center",
        bbox_to_anchor=(0.50, 0.856),
        frameon=False,
        fontsize=11.5,
        columnspacing=1.6,
    )
    figure.text(
        0.045,
        0.035,
        "Higher means more error. The horizontal axis counts projected steps. The unrestricted curve follows the best of three simultaneous starting points.",
        fontsize=12,
        color="#455b70",
    )
    dest = DEV_DIRECTORY / "ar09_vae" / "images" / "worst-case" / tag
    dest.mkdir(exist_ok=True, parents=True)
    figure.savefig(dest / "curves.png")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--tag", default="rgb256")
    args = parser.parse_args()
    assert args.tag.replace("_", "").isalnum()
    plot(args.tag, list(args.models))


if __name__ == "__main__":
    main()
