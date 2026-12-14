"""Audit matched controls, summarize Steppe 2× scores, and compare the fixed Axis detail crops."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from texture import REGIONS, SIZE, SOURCE, header

IMAGES = DEV_DIRECTORY / "ar09_vae" / "images" / "steppe"
PILOT = DEV_DIRECTORY / "ar09_vae" / "steppe"
EXPERIMENT = RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / "steppe"
ANALYSIS = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae"


def interval(values: np.ndarray) -> list[float]:
    """95% paired image bootstrap interval on a mean scalar difference."""
    generator = np.random.default_rng(20261212)
    means = np.concatenate(
        [generator.choice(values, size=(250, len(values))).mean(1) for _ in range(40)]
    )
    return np.quantile(means, [0.025, 0.975]).tolist()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def paired_grid(seams: dict, reference: dict) -> dict:
    """Compare jumps at 8k to 8k+4, holding the phase of the 2× downsampling grid fixed."""
    model = np.asarray(seams["per_image_energy"], dtype=np.float64)
    control = np.asarray(reference["per_image_energy"], dtype=np.float64)
    assert model.shape == control.shape and model.shape[1] == 8
    assert (model > 0).all() and (control > 0).all()
    phase = model.mean(0) ** 0.5
    np.testing.assert_allclose(phase, seams["phases"], rtol=1e-8)
    np.testing.assert_allclose(phase[0] / np.sqrt(model[:, 1:].mean()), seams["ratio"])
    baseline = control.mean(0) ** 0.5
    ratio = phase[0] / phase[4]
    generator = np.random.default_rng(20261212)
    values = np.column_stack((model[:, 0], model[:, 4], control[:, 0], control[:, 4]))
    estimates = []
    for _ in range(40):
        indices = generator.integers(0, len(model), (250, len(model)))
        edge, mid, ref_edge, ref_mid = values[indices].mean(1).T
        estimates.append(np.sqrt(edge / mid) - np.sqrt(ref_edge / ref_mid))
    low, high = np.quantile(np.concatenate(estimates), [0.025, 0.975])
    return dict(
        gradient_vs_midpoint=ratio,
        midpoint_difference=ratio - baseline[0] / baseline[4],
        midpoint_ci_low=low,
        midpoint_ci_high=high,
        midpoint_p95=np.quantile(np.sqrt(model[:, 0] / model[:, 4]), 0.95),
    )


def scores(
    names: list[str], paths: list[Path], smoke: bool, minute: int
) -> tuple[list[dict], dict]:
    reference = read(paths[0] / "per_image.json")
    controls = read(paths[0] / "metrics.json")["settings"]["controls"]
    expected = 16 if smoke else 1000
    assert reference["sample_names"] == [f"{i:04d}" for i in range(expected)]
    if not smoke:
        assert 7200 <= controls["seconds"] < 7210
        assert controls["steps"] > 1000 and [
            point["minute"] for point in controls["snapshots"]
        ] == [30, 60, 90]
    elif controls["steps"] != 16:
        raise ValueError(controls)
    assert controls["parameters"] == 47565288
    assert controls["images"] == controls["steps"] * 4
    rows = []
    for name, path in zip(names, paths, strict=True):
        metrics = read(path / "metrics.json")
        settings = metrics["settings"]
        assert settings["controls"] == controls
        assert settings["vae"] == name == settings["decoder"]
        assert (settings["smoke"], settings["minute"], settings["num_samples"]) == (
            smoke,
            minute,
            expected,
        )
        assert not settings["hff"] and settings["sampler"] == "Euler"
        assert (
            settings["steps"],
            settings["shift"],
            settings["temperature"],
            settings["seed"],
        ) == (30, 2, 1, 0)
        train = read(path.parent / "train.json")
        assert train["controls"] == controls and train["vae"]["name"] == name
        detail = read(path / "per_image.json")
        assert detail["sample_names"] == reference["sample_names"]
        assert abs(float(np.mean(detail["psnr"])) - metrics["quality"]["psnr"]) < 1e-5
        errors = np.array(detail["psnr"]) - reference["psnr"]
        low, high = interval(errors)
        stats = train["statistics"]
        ratio = np.array(stats["residual_std"]) / stats["std"]
        rows.append(
            dict(
                vae=name,
                **metrics["quality"],
                **metrics["efficiency"],
                psnr_delta=float(errors.mean()),
                ci_low=low,
                ci_high=high,
                wins=int((errors > 0).sum()),
                gradient_boundary_ratio=detail["seams"]["ratio"],
                phase_ratio=detail["seams"]["max_min"],
                **paired_grid(detail["seams"], reference["seams"]),
                normalized_residual_rms=float(np.mean(ratio**2) ** 0.5),
                encode_seconds=stats["training_encoding_seconds"],
                peak_training_gib=max(point["peak_memory_gb"] for point in train["history"]),
            )
        )
    return rows, controls


def compare_crops(
    names: list[str], paths: list[Path], destination: Path, smoke: bool, minute: int
) -> None:
    """Fixed 160² crops from saved predictions and targets, shown at 2× magnification."""
    regions = [record for record in REGIONS if record[0] < (16 if smoke else 32)]
    pitch = SIZE * 2 + 16
    left, top = 160, 151
    canvas = Image.new(
        "RGB", (left + pitch * (1 + len(names)), top + pitch * len(regions) + 30), "#112539"
    )
    draw = ImageDraw.Draw(canvas)
    heading = "Steppe 2×   /   pilot only" if smoke else f"Steppe 2×   /   {minute} minutes"
    header(draw, 26, 38, heading, 29, True)
    header(
        draw,
        26,
        79,
        "Axis v1    ·    512 → 1024    ·    30-step Euler    ·    160 px details at 2×",
        18,
    )
    for row, (index, x, y, label) in enumerate(regions):
        header(draw, 24, top + pitch * row + 140, label, 20, True)
        header(draw, 24, top + pitch * row + 170, f"#{index:04d}", 18)
        for column, (name, folder) in enumerate(
            zip(["Original", *names], [SOURCE, *[p / "images" for p in paths]], strict=True)
        ):
            position = left + column * pitch
            if row == 0:
                header(draw, position, top - 28, "FLUX.2" if name == "flux2" else name, 21, True)
            with Image.open(folder / f"{index:04d}.png") as image:
                assert image.size == (1024, 1024)
                crop = image.crop((x, y, x + SIZE, y + SIZE))
                canvas.paste(
                    crop.resize((2 * SIZE, 2 * SIZE), Image.Resampling.NEAREST),
                    (position, top + pitch * row),
                )
    canvas.save(destination)


def overview(
    rows: list[dict], paths: list[Path], controls: dict, destination: Path, smoke: bool, minute: int
) -> None:
    """Compare downstream quality with paired differences grouped by ground-truth detail level."""
    import matplotlib
    import torch

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = ["#173967", "#087967", "#BA661D", "#834AA4"]
    ink, muted, rule = "#142D48", "#536982", "#D9E3EC"
    labels = ["FLUX.2" if row["vae"] == "flux2" else row["vae"] for row in rows]
    count = 16 if smoke else 1000
    figure = plt.figure(figsize=(16, 10), dpi=141, facecolor="#F5F8FB")
    heading = (
        "Pilot only   /   Steppe 2×" if smoke else "Steppe 2× with different VAE representations"
    )
    figure.text(0.054, 0.933, heading, fontsize=23, weight="bold", color=ink)
    steps = (
        controls["steps"]
        if minute == 120
        else next(point["step"] for point in controls["snapshots"] if point["minute"] == minute)
    )
    duration = f"{controls['seconds']:.1f} seconds" if smoke else f"{minute} minutes"
    figure.text(
        0.054,
        0.886,
        f"47.6M parameters    /    {duration}    /    {steps:,} updates per VAE    /    Axis v1 · {count:,} images at 512 → 1024    /    30-step Euler · shift 2 · T 1",
        fontsize=12,
        color=muted,
    )
    table = figure.add_axes((0.054, 0.565, 0.892, 0.277))
    table.set_axis_off()
    positions = (0.006, 0.17, 0.265, 0.36, 0.53, 0.648, 0.759, 0.869, 0.993)
    headings = (
        "VAE",
        "Patch FID ↓",
        "FID ↓",
        "PSNR ↑",
        "ΔPSNR, 95% CI",
        "Wins",
        "LR MSE ×10⁴",
        "ΔE00",
        "8 px ratio",
    )
    for pos, label in zip(positions, headings, strict=True):
        table.text(
            pos,
            0.925,
            label,
            ha="left" if label == "VAE" else "right",
            va="center",
            color=ink,
            weight="bold",
            fontsize=11.4,
            transform=table.transAxes,
        )
    for i, (label, row) in enumerate(zip(labels, rows, strict=True)):
        y = 0.73 - 0.2 * i
        if not i % 2:
            table.add_patch(
                plt.Rectangle(
                    (-0.006, y - 0.084),
                    1.014,
                    0.175,
                    transform=table.transAxes,
                    color="white",
                    clip_on=False,
                )
            )
        comparison = (
            "reference"
            if i == 0
            else f"{row['psnr_delta']:+.2f}  [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]"
        )
        values = (
            label,
            f"{row['patch_fid']:.4f}",
            f"{row['fid']:.4f}",
            f"{row['psnr']:.3f}",
            comparison,
            "—" if i == 0 else f"{100 * row['wins'] / count:.1f}%",
            f"{row['low_res_mse'] * 1e4:.3f}",
            f"{row['chroma_ciede2000']:.3f}",
            f"{row['gradient_boundary_ratio']:.3f}",
        )
        for column, (x, value) in enumerate(zip(positions, values, strict=True)):
            table.text(
                x,
                y,
                value,
                ha="left" if column == 0 else "right",
                va="center",
                color=palette[i] if column == 0 else ink,
                fontsize=11 if column == 4 else 12.5,
                weight="bold" if column in (0, 1) else "normal",
                transform=table.transAxes,
            )
    dataset = SOURCE.parent
    detail = torch.load(dataset / "hff.pt", weights_only=True, map_location="cpu").numpy()[:count]
    assert detail.shape == (count,) and np.isfinite(detail).all()
    groups = np.array_split(np.argsort(detail, kind="stable"), 4 if smoke else 5)
    reference = np.array(read(paths[0] / "per_image.json")["psnr"])
    training = figure.add_axes((0.081, 0.181, 0.393, 0.309))
    paired = figure.add_axes((0.556, 0.181, 0.393, 0.309))
    for axis, heading in (
        (training, "Training velocity MSE"),
        (paired, "PSNR change from FLUX.2 by image detail"),
    ):
        axis.set_title(heading, fontsize=14, color=ink, loc="left", weight="bold", pad=12)
        axis.set_facecolor("white")
        axis.grid(color="#E3EBF3")
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=10, colors=muted, length=0, pad=5)
        for spine in axis.spines.values():
            spine.set_color(rule)
    paired.axhline(0, color=palette[0], linewidth=1.1)
    for i, (name, path) in enumerate(zip(labels, paths, strict=True)):
        history = read(path.parent / "train.json")["history"]
        points = [r for r in history if r["step"] <= steps]
        stride = max(1, len(points) // 50)
        if points:
            batches = [points[j : j + stride] for j in range(0, len(points), stride)]
            x = [np.mean([p["seconds"] for p in batch]) / (1 if smoke else 60) for batch in batches]
            y = [np.mean([p["loss"] for p in batch]) for batch in batches]
            training.plot(
                x, y, label=name, color=palette[i], marker="o" if len(y) < 2 else None, linewidth=2
            )
        if i == 0:
            continue
        differences = np.array(read(path / "per_image.json")["psnr"]) - reference
        delta = np.array([differences[batch].mean() for batch in groups])
        bounds = np.array([interval(differences[batch]) for batch in groups])
        coordinates = np.arange(len(groups)) + 0.1 * (i - len(rows) / 2)
        paired.errorbar(
            coordinates,
            delta,
            yerr=np.abs(bounds.T - delta),
            color=palette[i],
            capsize=3,
            linewidth=1.5,
            marker="o",
            markersize=5,
        )
    training.set_xlabel(
        "Training seconds" if smoke else "Training minutes", color=muted, labelpad=7
    )
    training.legend(loc="best", fontsize=10, frameon=False, ncol=2, labelcolor=ink)
    paired.set_xticks(
        np.arange(len(groups)), ["Lowest", *[str(i) for i in range(2, len(groups))], "Highest"]
    )
    paired.set_xlabel(
        f"Ground-truth HFF rank groups of {len(groups[0])} images", color=muted, labelpad=7
    )
    paired.set_ylabel("ΔPSNR in dB", color=muted, labelpad=7)
    figure.text(
        0.054,
        0.082,
        "Wins count images with higher PSNR. Intervals use a paired image bootstrap at one training seed. HFF groups are for analysis only.",
        fontsize=11,
        color=muted,
    )
    figure.text(
        0.054,
        0.045,
        "The 8 px ratio compares residual gradients across block boundaries and interiors. Each model trains in its own standardized latent space.",
        fontsize=11,
        color=muted,
    )
    figure.savefig(destination)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--minute", choices=(30, 60, 90, 120), type=int, default=120)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    names = args.models
    assert names[0] == "flux2" and len(set(names)) == len(names)
    assert args.smoke or len(names) == 4
    base = PILOT / "results" if args.smoke else EXPERIMENT
    suffix = "benchmark" if args.minute == 120 else f"benchmark_{args.minute:02d}"
    paths = [base / name / suffix for name in names]
    rows, controls = scores(names, paths, args.smoke, args.minute)
    directory = PILOT if args.smoke else IMAGES
    directory.mkdir(exist_ok=True, parents=True)
    tag = "smoke" if args.smoke else f"axis-1k-{args.minute}min"
    directory_csv = PILOT if args.smoke else ANALYSIS
    with (directory_csv / f"steppe-{tag}.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    compare_crops(names, paths, directory / f"crops-{tag}.png", args.smoke, args.minute)
    overview(rows, paths, controls, directory / f"comparison-{tag}.png", args.smoke, args.minute)
    print(
        f"Matched {controls['steps']:,} updates, {controls['images']:,} pairs, {controls['seconds']:.2f} seconds per GPU"
    )
    print("VAE  patch_fid  fid  PSNR  delta  low  high  low_res_mse  ΔE00   boundary   peak_GiB")
    for row in rows:
        print(
            row["vae"],
            *(
                round(row[key], 6)
                for key in (
                    "patch_fid",
                    "fid",
                    "psnr",
                    "psnr_delta",
                    "ci_low",
                    "ci_high",
                    "low_res_mse",
                    "chroma_ciede2000",
                    "gradient_boundary_ratio",
                    "peak_training_gib",
                )
            ),
        )


if __name__ == "__main__":
    main()
