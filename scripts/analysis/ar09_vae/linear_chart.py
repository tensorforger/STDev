"""Show which parts of 2× upscaling admit a simple local linear prediction."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from generation import IMAGE, INK, MUTED, PAPER, ROOT, STYLES, group, records

SOURCE = ROOT / "linear_upscale"
LABELS = {
    "flux2": "FLUX.2 full",
    "kvae": "KVAE 3.0",
    "0128": "0128   Local FLUX.2",
    "0129": "0129   FLUX.2 target",
    "0130": "0130   Wide WiT",
    "0131": "0131   WiT + KVAE",
    "0132": "0132   Gram 9.6",
    "0133": "0133   Local KVAE",
    "0134": "0134   FLUX.2 + WiT",
    "0135": "0135   WiT + 16 targets",
}


def bootstrap(values: dict) -> dict[str, np.ndarray]:
    """Resample the same Axis photos for the numerators and denominators of each metric."""
    draws = np.random.default_rng(20261212).integers(0, 128, (10000, 128))

    def mean(key: str) -> np.ndarray:
        data = np.asarray(values[key])
        assert data.shape == (128,)
        return np.r_[data.mean(), data[draws].mean(1)]

    return dict(
        explained=100 * (1 - mean("local_hr") / mean("target")),
        reduction=100 * (1 - mean("local") / mean("bilinear")),
        direct=mean("rgb_psnr"),
        velocity=mean("linear_0.5") / mean("isotropic_0.5"),
    )


def draw(names: list[str], side: int) -> None:
    assert names[0] == "flux2"
    benchmark = {r["name"]: r for r in records(120)}
    rows = []
    for name in names:
        data = json.loads((SOURCE / str(side) / f"{name}.json").read_text())
        assert data["name"] == name and data["side"] == side
        if not rows:
            reference = data
        assert all(data[k] == reference[k] for k in ("train", "axis", "rgb", "ridge", "levels"))
        rows.append(bootstrap(data["metrics"]))
    figures, panels = plt.subplots(
        1, 3, figsize=(16.6, 6.6 + len(rows) * 0.46), dpi=140, facecolor=PAPER
    )
    figures.subplots_adjust(left=0.246, right=0.947, bottom=0.213, top=0.705, wspace=0.354)
    figures.text(
        0.048,
        0.901,
        "What can a neighborhood of low-resolution codes predict?",
        color=INK,
        fontsize=23,
        weight="bold",
    )
    figures.text(
        0.048,
        0.839,
        f"Linear fits on 128 training photographs   /   128 fixed Axis v1 photos   /   {side // 2}² → {side}²   /   Three-by-three latent neighborhoods   /   No decoder",
        color=MUTED,
        fontsize=12.4,
    )
    table = []
    for column, (panel, key, caption) in enumerate(
        zip(
            panels,
            ("explained", "direct", "velocity"),
            ("HR code variance explained  ↑", "Direct RGB PSNR  ↑", "Velocity error ratio  ↓"),
            strict=True,
        )
    ):
        panel.set_title(caption, loc="left", weight="bold", fontsize=13.2, color=INK, pad=14)
        panel.axvline(rows[0][key][0], color="#456483", lw=1, ls="--")
        panel.set_xlabel(
            ("Percent", "dB", "Relative to Gaussian baseline")[column],
            color=MUTED,
            fontsize=11.4,
            labelpad=11,
        )
        panel.set_yticks(range(len(rows)), [LABELS[n] for n in names] if not column else [])
        panel.set_ylim(len(rows) - 0.43, -0.6)
        panel.tick_params(axis="both", length=0, pad=9, labelsize=11, colors=INK)
        panel.grid(axis="x", color="#E1E9F0")
        for spine in panel.spines.values():
            spine.set_color("#D5DFEC")
        for i, (name, row) in enumerate(zip(names, rows, strict=True)):
            values = row[key]
            point = values[0]
            low, high = np.quantile(values[1:], [0.025, 0.975])
            delta_low, delta_high = np.quantile((values - rows[0][key])[1:], [0.025, 0.975])
            table.append(
                dict(
                    name=name,
                    key=key,
                    point=point,
                    low=low,
                    high=high,
                    delta=point - rows[0][key][0],
                    delta_low=delta_low,
                    delta_high=delta_high,
                )
            )
            color, marker = STYLES[group(benchmark[name])]
            panel.plot([low, high], [i, i], color=color, lw=2.2)
            panel.plot(point, i, marker, ms=8, mec="white", color=color)
            panel.annotate(
                f"{point:.{(1, 2, 3)[column]}f}",
                (high, i),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color=color,
                fontsize=11,
                weight="bold",
            )
        xmin, xmax = panel.get_xlim()
        panel.set_xlim(xmin, xmax + 0.245 * (xmax - xmin))
    figures.text(
        0.048,
        0.095,
        "Dashed lines mark FLUX.2. Intervals use 10,000 resamples of the same evaluation images. The RGB fit predicts 16×16 pixel tiles directly from the input codes.",
        fontsize=11,
        color=INK,
    )
    figures.text(
        0.048,
        0.046,
        "Velocity uses a Gaussian conditional model at noise level 0.5. It predicts velocity given the noisy target. The trained Steppe sampler is evaluated separately.",
        fontsize=11,
        color=MUTED,
    )
    folder = IMAGE / "steppe"
    folder.mkdir(exist_ok=True, parents=True)
    tag = f"linear-{side}-{'-'.join(names)}"
    figures.savefig(folder / f"{tag}.png")
    plt.close(figures)
    with (SOURCE / f"{tag}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(folder / f"{tag}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    draw(args.models, 1024 if args.full else 256)
