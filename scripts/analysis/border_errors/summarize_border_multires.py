"""Plot and summarize the resolution-dependent border benchmark."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "outputs/analysis/border_multires"
SIDES = ("top", "bottom", "left", "right")


def format_values(values: np.ndarray) -> str:
    return " / ".join(f"{value:+.2f}" if np.isfinite(value) else "—" for value in values)


def main() -> None:
    rows = []
    for directory in sorted(OUTPUT.iterdir()):
        if not (directory / "manifest.json").exists():
            continue
        manifest = json.loads((directory / "manifest.json").read_text())
        names = manifest["paths"]
        figure, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
        map_figure, map_axes = plt.subplots(len(names), 4, figsize=(12, 3*len(names)), constrained_layout=True)
        for index, name in enumerate(names):
            with np.load(directory / f"{name}.npz") as data:
                profiles = data["profiles"]
                profile = profiles.mean(0)
                local = profile[:, 32:64].mean(1)
                excess = profile[:, :16].mean(1) - local
                outer = profile[:, :4].mean(1) - local
                chroma = excess[:, 2] - excess[:, 0]
                tail = profiles[:, :, :16, 3].mean(2) - profiles[:, :, 32:64, 3].mean(2)
                latent_path = directory / f"{name}_latent_profiles.npy"
                latent_excess = np.full(4, np.nan)
                if latent_path.exists():
                    latent = np.load(latent_path).mean(0)
                    latent_excess = latent[:, :16].mean(1) - latent[:, 32:64].mean(1)
                rows.append((directory.name, name, len(profiles), outer[:, 3], excess[:, 3],
                             chroma, tail.max(0), latent_excess))
                for side, label in enumerate(SIDES):
                    axes[0, side].plot(profile[side, :64, 3] - local[side, 3], label=name)
                    axes[1, side].plot(profile[side, :64, 2] - profile[side, :64, 0]
                                       - local[side, 2] + local[side, 0], label=name)
                    axes[0, side].set_title(label)
                maps = [data["mae"], *np.moveaxis(data["signed_rgb"], -1, 0)]
                for axis, map_data, label, limits, cmap in zip(
                        map_axes[index], maps, ("MAE", "Red bias", "Green bias", "Blue bias"),
                        ((0, 20), (-10, 10), (-10, 10), (-10, 10)),
                        ("magma", "RdBu_r", "RdBu_r", "RdBu_r")):
                    plot = axis.imshow(map_data, vmin=limits[0], vmax=limits[1], cmap=cmap)
                    axis.set_title(f"{name}: {label}", fontsize=9)
                    axis.axis("off")
                    map_figure.colorbar(plot, ax=axis, shrink=.7)
        for axis in axes.flat:
            axis.axhline(0, color="gray", linewidth=.6)
            axis.set_xlabel("Distance from edge (px)")
            axis.grid(alpha=.2)
        axes[0, 0].set_ylabel("RGB MAE excess")
        axes[1, 0].set_ylabel("Blue minus red bias excess")
        axes[0, -1].legend(fontsize=8)
        figure.suptitle(directory.name)
        map_figure.suptitle(directory.name)
        figure.savefig(directory / "profiles.png", dpi=150)
        map_figure.savefig(directory / "maps.png", dpi=120)
        plt.close(figure)
        plt.close(map_figure)
    lines = ["# Multi-resolution border benchmark", "",
             "Paired original high-resolution Axis-V1 photos (one per category), center fit at each target H×W.",
             "ComfyUI native H3, FLUX.2 small decoder round-trip, released translators and spatial upscalers. RGB error units 0–255.",
             "All tuples top / bottom / left / right. Local reference distance 32–63 px; corners excluded.", "",
             "| H×W | Model | N | 4px MAE excess | 16px MAE excess | 16px blue-red bias excess | Max individual 16px MAE excess | Packed latent MAE excess (16px) |",
             "|---|---|---:|---|---|---|---|---|"]
    for size, name, count, *values in rows:
        lines.append(f"| {size} | {name} | {count} | " + " | ".join(format_values(value) for value in values) + " |")
    (ROOT / "reports/h3_translator/border_multires.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
