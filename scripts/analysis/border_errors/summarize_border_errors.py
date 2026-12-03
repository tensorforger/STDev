"""Compare edge profiles and write a compact Markdown benchmark report."""

import matplotlib.pyplot as plt
import numpy as np
from benchmark_border_errors import OUTPUT, ROOT, SIDES, edge_profiles


def main() -> None:
    rows = []
    groups = {}
    for path in sorted(OUTPUT.glob("*.npz")):
        with np.load(path) as data:
            profiles = data["per_image_mae_profiles"]
            mae = profiles.mean(0)
            signed = edge_profiles(data["signed_rgb"])
            local = mae[:, 32:64].mean(1)
            excess = profiles[:, :, :16].mean(2) - profiles[:, :, 32:64].mean(2)
            rows.append((path.stem, len(profiles), mae[:, :4].mean(1)-local,
                         excess.mean(0), (excess > 5).mean(0)*100,
                         (signed[:, :16].mean(1)-signed[:, 32:64].mean(1))))
            groups.setdefault(path.stem.split("_")[0], []).append((path.stem, mae, signed))
    for group, items in groups.items():
        figure, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
        for label, mae, signed in items:
            for index, side in enumerate(SIDES):
                axes[0, index].plot(mae[index, :64]-mae[index, 32:64].mean(), label=label)
                chroma = signed[index, :, 2] - signed[index, :, 0]
                axes[1, index].plot(chroma[:64]-chroma[32:64].mean(), label=label)
                axes[0, index].set_title(side)
        for axis in axes.flat:
            axis.axhline(0, color="gray", linewidth=.6)
            axis.set_xlabel("Distance from edge (px)")
            axis.grid(alpha=.2)
        axes[0, 0].set_ylabel("RGB MAE excess (0–255)")
        axes[1, 0].set_ylabel("Blue minus red bias excess (0–255)")
        axes[0, -1].legend(fontsize=6)
        figure.savefig(OUTPUT / f"{group}_profiles.png", dpi=150)
        plt.close(figure)
    lines = ["# Border error benchmark", "",
             "Axis-V1 1k, 1024×1024. Re-scored existing decoded benchmark PNGs against their exact paired ground truth (no new inference: CUDA unavailable). H3 paths are the December 1 ComfyUI release benchmark, including FLUX.2 small decoder for Steppe. Flux oracle is a 32-image subset with full decoder, not a matched small-decoder control.", "",
             "RGB errors are in 8-bit units. Strips exclude 64 px at corners; baseline is distance 32–63 px from the same side. Interior is not a fair baseline due to centered subjects. Positive excess means worse error than nearby content. All tuples are top/bottom/left/right.", "",
             "| Model | N | MAE excess first 4 px | MAE excess first 16 px | % images with 16px excess >5 |",
             "|---|---:|---|---|---|"]
    for label, count, first, second, tail, signed in rows:
        values = [" / ".join(f"{value:.2f}" for value in array) for array in (first, second, tail)]
        lines.append(f"| {label} | {count} | " + " | ".join(values) + " |")
    lines += ["", "## Signed color shift", "",
              "Mean signed RGB in first 16 px minus same-side 32–63 px band (positive = brighter channel).", "",
              "| Model | Top RGB | Bottom RGB | Left RGB | Right RGB |",
              "|---|---|---|---|---|"]
    for label, _, _, _, _, signed in rows:
        values = [" / ".join(f"{value:+.2f}" for value in array) for array in signed]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    lines += ["", "## Artifacts", "", "- `outputs/analysis/border_errors/`: full-resolution average MAE, MSE, signed RGB arrays (NPZ), per-image edge profiles, numeric JSON summaries, heatmaps and edge profile plots.",
              "- Reproduce: `MPLCONFIGDIR=/tmp/mpl-border .venv/bin/python scripts/analysis/border_errors/benchmark_border_errors.py`, then `.venv/bin/python scripts/analysis/border_errors/summarize_border_errors.py`."]
    (ROOT / "reports/h3_translator/border_errors.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
