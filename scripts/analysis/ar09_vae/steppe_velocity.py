"""Measure validation velocity error at common noise levels and saved Steppe checkpoints."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(Path(__file__).parent))
from protocol import (
    ARCHITECTURE,
    Experiment,
    architecture,
    file_digest,
    scales,
    set_residual_scale,
    write_json,
)
from steppe import ANALYSIS, IMAGES, PILOT, interval, read

LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)
MINUTES = (30, 60, 90, 120)
SEED = 51702


def path(name: str, smoke: bool) -> Path:
    return (PILOT if smoke else ANALYSIS) / "steppe_velocity" / f"{name}.json"


def reduce_error(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compare two float32 velocities [B,32,128,128] in normalized flow units and return [B]."""
    return (estimate - target).square().mean((1, 2, 3))


def shrunk_velocity(mixture: torch.Tensor, sigma: float) -> torch.Tensor:
    """Conditional mean velocity for a standard Gaussian prior and noise on [B,32,128,128]."""
    alpha = 1.0 - sigma
    return mixture * ((sigma - alpha) / (alpha**2 + sigma**2))


@torch.inference_mode()
def measure(name: str, smoke: bool) -> None:
    experiment = Experiment(name, smoke)
    device = "cpu" if smoke else "cuda"
    stats = experiment.statistics()
    trained = read(experiment.output / "train.json")
    assert trained["statistics"] == stats and trained["controls"]["architecture"] == file_digest(
        ARCHITECTURE
    )
    controls = trained["controls"]
    module, _ = architecture()
    set_residual_scale(module, stats)
    center, spread, residual = scales(stats, device)
    high, low = experiment.maps(evaluation=True)
    total = 2 if smoke else 128
    batch = 1 if smoke else 4
    indices = ((np.arange(total) + 0.5) * len(high) / total).astype(int)
    assert len(set(indices.tolist())) == total and total % batch == 0
    levels = (0.1, 0.5, 0.9) if smoke else LEVELS
    rows = []
    hashes = []
    for minute in [120] if smoke else MINUTES:
        weights = experiment.output / (
            "model.safetensors" if minute == 120 else f"minute_{minute:02d}.safetensors"
        )
        model = module.build_model()
        model.load_state_dict(load_file(weights))
        model.to(device).eval().requires_grad_(False)
        noise_stream = torch.Generator(device="cpu").manual_seed(SEED)
        noise_hash = hashlib.sha256()
        results = {str(s): dict(error=[], gaussian=[], standardized_hr=[]) for s in levels}
        for start in range(0, total, batch):
            index = indices[start : start + batch]
            target = torch.from_numpy(high[index]).to(device)
            source = torch.from_numpy(low[index]).to(device)
            conditioning = (source - center) / spread
            clean = module.to_flow_space((target - center) / spread, conditioning)
            torch.testing.assert_close(
                module.from_flow_space(clean, conditioning) * spread + center,
                target,
                atol=1e-5,
                rtol=1e-5,
            )
            draw = torch.randn(clean.shape, generator=noise_stream)
            noise_hash.update(draw.numpy())
            noise = draw.to(device)
            velocity = noise - clean
            for sigma in levels:
                noisy = clean + sigma * velocity
                time = torch.full((len(index),), sigma, device=device)
                with torch.autocast(device, dtype=module.TRAINING_DTYPE, enabled=not smoke):
                    prediction = model(noisy, time, conditioning).float()
                empirical = reduce_error(prediction, velocity)
                baseline = reduce_error(shrunk_velocity(noisy, sigma), velocity)
                hr_error = (
                    ((noisy - sigma * prediction - clean) * (residual / spread))
                    .square()
                    .mean((1, 2, 3))
                )
                assert torch.isfinite(empirical).all() and (baseline > 0).all()
                record = results[str(sigma)]
                record["error"].extend(empirical.tolist())
                record["gaussian"].extend(baseline.tolist())
                record["standardized_hr"].extend(hr_error.tolist())
        hashes.append(noise_hash.hexdigest())
        rows.append(
            dict(minute=minute, weights=file_digest(weights), noise=hashes[-1], errors=results)
        )
        print(
            name,
            minute,
            [
                round(np.mean(item["error"]) / np.mean(item["gaussian"]), 4)
                for item in results.values()
            ],
            flush=True,
        )
        del model
    assert len(set(hashes)) == 1
    write_json(
        path(name, smoke),
        dict(
            name=name,
            controls=controls,
            indices=indices.tolist(),
            rows=rows,
            seed=SEED,
            smoke=smoke,
        ),
    )


def summarize(names: list[str], smoke: bool) -> list[dict]:
    assert names[0] == "flux2"
    source = read(path(names[0], smoke))
    rows = []
    for name in names:
        data = read(path(name, smoke))
        for key in ("controls", "indices", "seed", "smoke"):
            assert source[key] == data[key]
        for model, baseline in zip(data["rows"], source["rows"], strict=True):
            for key in ("minute", "noise"):
                assert model[key] == baseline[key]
            if model["minute"] == 120:
                folder = Experiment(name, smoke).output / "benchmark"
                benchmark = read(folder / "metrics.json")
                assert benchmark["settings"]["weights"] == model["weights"]
                assert benchmark["settings"]["controls"] == data["controls"]
            for level, record in model["errors"].items():
                reference = baseline["errors"][level]
                raw = np.asarray(record["error"])
                change = raw - np.asarray(reference["error"])
                low, high = interval(change)
                rows.append(
                    dict(
                        name=name,
                        minute=model["minute"],
                        sigma=float(level),
                        velocity_mse=float(raw.mean()),
                        relative_mse=float(raw.mean() / np.mean(record["gaussian"])),
                        standardized_hr_mse=float(np.mean(record["standardized_hr"])),
                        change=float(change.mean()),
                        lower=low,
                        upper=high,
                    )
                )
    destination = path(names[0], smoke).parent / "comparison.csv"
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(destination)
    return rows


def plot(rows: list[dict], names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from generation import INK, MUTED, PAPER

    figure, panels = plt.subplots(1, 3, figsize=(16.5, 7.7), dpi=140, facecolor=PAPER)
    figure.subplots_adjust(left=0.064, right=0.964, top=0.69, bottom=0.235, wspace=0.245)
    figure.text(
        0.055,
        0.901,
        "How quickly does Steppe learn each latent residual?",
        color=INK,
        fontsize=22,
        weight="bold",
    )
    figure.text(
        0.055,
        0.832,
        "Axis v1   /   128 fixed validation photographs   /   Matched initial noise   /   One prediction using the true noisy target   /   Lower error is better",
        color=MUTED,
        fontsize=12.8,
    )
    colors = ("#1B407B", "#B4532B", "#178571", "#8C4E9D")
    for panel, level in zip(panels, (0.1, 0.5, 0.9), strict=True):
        panel.set_title(
            f"Noise coefficient   {level:g}",
            loc="left",
            pad=11,
            weight="bold",
            fontsize=14,
            color=INK,
        )
        panel.grid(axis="y", color="#DEE7F1")
        panel.set_xticks(MINUTES, [f"{m} min" for m in MINUTES])
        panel.tick_params(length=0, pad=7, colors=MUTED)
        for spine in panel.spines.values():
            spine.set_color("#D7E1EA")
        for i, name in enumerate(names):
            group = [r for r in rows if r["name"] == name and r["sigma"] == level]
            assert [r["minute"] for r in group] == list(MINUTES)
            panel.plot(
                MINUTES,
                [r["relative_mse"] for r in group],
                color=colors[i],
                marker="osD^"[i],
                mec="white",
                ms=8,
                lw=2.2,
                label="FLUX.2" if name == "flux2" else name,
            )
        panel.margins(0.10, 0.13)
    panels[0].set_ylabel(
        "Velocity MSE / Gaussian baseline MSE", color=INK, fontsize=11.4, labelpad=9
    )
    legend = panels[0].get_legend_handles_labels()
    figure.legend(
        *legend,
        ncol=len(names),
        loc="center",
        bbox_to_anchor=(0.5, 0.763),
        frameon=False,
        labelcolor=INK,
        fontsize=12,
    )
    figure.text(
        0.055,
        0.117,
        "Each point uses raw Steppe weights. The baseline uses only the noisy residual and assumes independent unit Gaussian residuals and noise.",
        color=INK,
        fontsize=11.5,
    )
    figure.text(
        0.055,
        0.068,
        "Errors depend on how much the latent representation can be predicted from its low-resolution counterpart. See the 30-step image benchmark for generation quality.",
        color=MUTED,
        fontsize=11.1,
    )
    target = IMAGES / "velocity-axis-128.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target)
    plt.close(figure)
    print(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        for name in args.models:
            measure(name, args.smoke)
    if args.report_only or len(args.models) > 1:
        rows = summarize(args.models, args.smoke)
        if not args.smoke:
            plot(rows, args.models)


if __name__ == "__main__":
    main()
