"""Spatial fidelity analysis of saved Axis-V1 benchmark predictions."""
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "outputs/analysis/border_errors"
SIDES = ("top", "bottom", "left", "right")


def load_image(path: Path) -> np.ndarray:
    """RGB image in byte units, float32 [H, W, 3]."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)


def edge_profiles(error: np.ndarray) -> np.ndarray:
    """Mean error by distance from each side, excluding 64px corners."""
    return np.stack((error[:128, 64:-64].mean(1),
                     error[-128:, 64:-64].mean(1)[::-1],
                     error[64:-64, :128].mean(0),
                     error[64:-64, -128:].mean(0)[::-1]))


def analyze(label: str, predictions: Path, reference: Path) -> None:
    names = sorted(path.name for path in predictions.glob("*.png"))
    if not names:
        raise ValueError(predictions)
    total = np.zeros((1024, 1024, 5), dtype=np.float64)
    profiles = []
    for name in names:
        truth = load_image(reference / name)
        delta = load_image(predictions / name) - truth
        assert delta.shape == (1024, 1024, 3)
        absolute_error = np.abs(delta).mean(2)
        squared_error = np.square(delta).mean(2)
        total[:, :, :3] += delta
        total[:, :, 3] += absolute_error
        total[:, :, 4] += squared_error
        profiles.append(edge_profiles(absolute_error))
    average = total / len(names)
    profiles = np.stack(profiles)
    np.savez_compressed(OUTPUT / f"{label}.npz", signed_rgb=average[:, :, :3],
                        mae=average[:, :, 3], mse=average[:, :, 4],
                        per_image_mae_profiles=profiles, names=names)
    interior = float(average[128:-128, 128:-128, 3].mean())
    summary = {"count": len(names), "interior_mae": interior, "sides": {}}
    signed = edge_profiles(average[:, :, :3])
    for index, side in enumerate(SIDES):
        summary["sides"][side] = {
            str(width): {"mae": float(profiles[:, index, :width].mean()),
                         "signed_rgb": signed[index, :width].mean(0).tolist(),
                         "p95_image_mae": float(np.quantile(profiles[:, index, :width].mean(1), .95))}
            for width in (1, 4, 8, 16, 32, 64)
        }
    (OUTPUT / f"{label}.json").write_text(json.dumps(summary, indent=2))
    figure, axes = plt.subplots(1, 4, figsize=(15, 4), constrained_layout=True)
    for axis, data, title, low, high, color in zip(
            axes, [average[:, :, 3], *np.moveaxis(average[:, :, :3], -1, 0)],
            ["Mean absolute RGB error", "Signed red", "Signed green", "Signed blue"],
            [0, -5, -5, -5], [20, 5, 5, 5], ["magma", "RdBu_r", "RdBu_r", "RdBu_r"]):
        plot = axis.imshow(data, vmin=low, vmax=high, cmap=color)
        axis.set_title(title)
        axis.axis("off")
        figure.colorbar(plot, ax=axis, shrink=.7)
    figure.suptitle(f"{label} | n={len(names)} | RGB 0–255")
    figure.savefig(OUTPUT / f"{label}.png", dpi=160)
    plt.close(figure)
    print(label, interior, [round(profiles[:, i, :16].mean(), 2) for i in range(4)], flush=True)


def main() -> None:
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = ROOT / "outputs/benchmarks"
    flux = ROOT / "data/benchmarks/axis_v1_1k_flux2_2x/ground_truth"
    wan = ROOT / "data/benchmarks/axis_v1_1k_wan_2x/ground_truth"
    for model in ("steppe_1step", "steppe_base", "h3", "p_h3", "ostris"):
        analyze(f"h3_{model}", raw / "h3_vae_comparison" / model, flux)
    for prefix, directory, reference, models in (
        ("flux", "flux_upscale_benchmark_axis_v1_1k", flux,
         ("ours_distilled_1_step_200m", "ours_base_30_steps_200m", "ours_distilled_1_step_20m", "decode_bicubic")),
        ("wan", "upscale_benchmark_axis_v1_1k", wan,
         ("ours_distilled_1_step_200m", "ours_base_20_steps", "ours_distilled_1_step_20m", "decode_bicubic"))):
        for model in models:
            analyze(f"{prefix}_{model}", raw / directory / model / "images", reference)
    analyze("flux_oracle_subset", raw / "vae_roundtrip_axis_v1_1k/flux2/images", flux)


if __name__ == "__main__":
    main()
