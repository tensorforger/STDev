"""Measure learning curves on a fixed Axis subset and retain the full benchmark separately."""

import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    DEV_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_DIRECTORY,
    research_run_directory,
)

PHASE = "ar09_vae"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / PHASE / "curves"
PLOTS = DEV_DIRECTORY / PHASE / "images" / "curves"
sys.path.insert(0, str(RESEARCH_DIRECTORY / PHASE))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(Path(__file__).parent))
from results import configuration


def setup(name: str) -> tuple[Path, dict, dict]:
    """Get full training and reference evaluation records."""
    root = research_run_directory(PHASE, "run_" + name)
    train = json.loads((root / "train.json").read_text())
    benchmark = json.loads((root / "benchmark" / "metrics.json").read_text())
    assert benchmark["settings"]["num_samples"] == 1000
    assert benchmark["settings"]["sampler"] == "posterior mean"
    assert benchmark["settings"]["hff"] is None
    return root, train, benchmark


def measure(name: str, count: int) -> None:
    """Evaluate every stored state including the final one using the same lossless images."""
    import torch
    import vae_roundtrip as standard

    from stdev.benchmark.run_files import load_run

    assert 0 < count <= 1000 and count % 4 == 0
    root, train, benchmark = setup(name)
    canonical = json.loads((root / "benchmark" / "per_image.json").read_text())
    indices = ((np.arange(count) + 0.5) * 1000 / count).astype(int)
    names = [canonical["sample_names"][i] for i in indices]
    assert len(set(names)) == len(names)
    output = OUTPUT / f"axis{count}" / name
    output.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        name=name,
        training=configuration(name),
        parameters=benchmark["parameters"],
        full=benchmark["quality"],
        samples=names,
        sampler="posterior mean",
        hff=None,
        dtype="torch.bfloat16",
    )
    path = output / "curve.json"
    if path.is_file():
        prior = json.loads(path.read_text())
        previous = prior.pop("points")
        assert metadata == prior
    else:
        previous = []
    torch.manual_seed(0)
    experiment = load_run(RESEARCH_DIRECTORY / PHASE / "runs" / f"run_{name}.py")
    model = experiment.build()
    truth = standard.GroundTruthSet(standard.DATASET_DIRECTORY / "ground_truth", names)
    snapshots = list(train["snapshots"])
    if (root / "checkpoints" / "minute_00.pt").is_file():
        snapshots.insert(0, dict(minute=0, seconds=0, steps=0, save_time=0))
    snapshots.append(
        dict(
            minute=round(train["seconds"] / 60),
            seconds=train["seconds"],
            steps=train["steps"],
            save_time=0,
        )
    )
    assert [s["minute"] for s in snapshots[: len(previous)]] == [s["minute"] for s in previous]
    with tempfile.TemporaryDirectory(dir=output) as cache, torch.inference_mode():
        for snapshot in snapshots[len(previous) :]:
            minute = snapshot["minute"]
            final = snapshot["steps"] == train["steps"]
            checkpoint = "model.pt" if final else f"minute_{minute:02d}.pt"
            state = torch.load(
                root / "checkpoints" / checkpoint, weights_only=True, map_location="cpu", mmap=True
            )
            model.load_state_dict(state, strict=True, assign=True)
            del state
            model.to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last).eval()
            torch.manual_seed(0)
            quality, individual = standard.evaluate_roundtrip(model, truth, Path(cache), None)
            assert all(math.isfinite(value) for value in quality.values())
            if final:
                for key in ("psnr", "mse", "ciede2000"):
                    delta = np.asarray(individual[key]) - np.asarray(canonical[key])[indices]
                    print(
                        name,
                        key,
                        "final subset replay delta",
                        np.mean(delta),
                        np.max(np.abs(delta)),
                        flush=True,
                    )
                    assert (
                        abs(np.mean(delta)) < {"psnr": 0.02, "mse": 0.0002, "ciede2000": 0.03}[key]
                    )
            point = dict(
                **snapshot, samples=snapshot["steps"] * metadata["training"]["batch"], **quality
            )
            print(name, point, flush=True)
            previous.append(point)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(dict(**metadata, points=previous), indent=2, allow_nan=False)
            )
            temporary.replace(path)


def describe(record: dict) -> str:
    configuration = record["training"]
    name = record["name"]
    recipe = {
        "0128": "Local FLUX.2   •   Gram 4.8",
        "0129": "Local FLUX.2   •   FLUX.2 teacher",
        "0130": "Scratch WiT   •   no teacher",
        "0131": "Scratch WiT   •   KVAE teacher",
        "0132": "Local FLUX.2   •   Gram 9.6",
        "0133": "Local KVAE   •   KVAE teacher",
        "0134": "FLUX.2 encoder + WiT   •   FLUX.2 teacher",
        "0135": "Scratch WiT   •   16 KVAE targets",
    }
    lr = f"{configuration['learning_rate']:.0e}".replace("e-0", "e−")
    if name in recipe:
        rates = lr + " / 3e−4" if name == "0134" else lr
        return f"{name}   {recipe[name]}   {rates}"
    architecture = {"LocalFlux": "Local FLUX.2", "LocalKVAE": "Local KVAE", "Pyramid": "WiT"}.get(
        configuration["architecture"], configuration["architecture"]
    )
    initialization = configuration["initialization"]
    start = (
        "scratch"
        if initialization == "random"
        else "pyramid"
        if initialization.startswith("pyramid")
        else "pretrained"
    )
    if configuration["architecture"] == "Hybrid":
        return f"{name}   {initialization}"
    return f"{name}   {architecture}   {start}   {lr}"


def plot(names: list[str], count: int, by_samples: bool) -> None:
    """Plot the two reconstruction scores, actual optimization progress and throughput."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    palette = ["#955815", "#007564", "#8240AD", "#225ABB", "#C5374B", "#00586B"]
    assert 1 <= len(names) <= len(palette)
    records = [
        json.loads((OUTPUT / f"axis{count}" / name / "curve.json").read_text()) for name in names
    ]
    assert all(r["samples"] == records[0]["samples"] for r in records)
    for r in records:
        assert r["points"][-1]["steps"] == setup(r["name"])[1]["steps"]
    minutes = records[0]["points"][-1]["minute"]
    assert all(r["points"][-1]["minute"] == minutes for r in records)
    times = sorted({point["minute"] for record in records for point in record["points"]})
    interval = (
        f"Markers every {times[1] - times[0]} minutes."
        if len(times) > 1 and len(set(np.diff(times))) == 1
        else "Saved checkpoints only."
    )
    PLOTS.mkdir(parents=True, exist_ok=True)
    tag = "-".join(names)
    series = []
    for r in records:
        for point in r["points"]:
            series.append(dict(run=r["name"], parameters=r["parameters"], **r["training"], **point))
    if not by_samples:
        with (PLOTS / f"training-{tag}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(series[0]))
            writer.writeheader()
            writer.writerows(series)

    ink, muted = "#172D44", "#485D77"
    figure = plt.figure(figsize=(16.6, 10.3), dpi=133, facecolor="#F5F8FB")
    figure.text(
        0.054,
        0.932,
        "Quality by number of training crops"
        if by_samples
        else "Learning from scratch and from pretrained weights",
        color=ink,
        fontsize=24,
        weight="bold",
    )
    figure.text(
        0.054,
        0.886,
        f"Fixed {count} images from Axis v1 1k   /   1024² RGB   /   {16 * count:,} native patches   /   posterior mean   /   learning rate shown in legend",
        color=muted,
        fontsize=13,
    )
    handles = []
    for j, (field, title, left) in enumerate(
        (
            ("patch_fid", "Subset patch_fid    ↓    log scale", 0.070),
            ("psnr", "Subset PSNR    ↑    dB", 0.562),
        )
    ):
        axis = figure.add_axes((left, 0.385, 0.386, 0.357))
        axis.set_facecolor("white")
        axis.grid(color="#DEE7F1")
        axis.tick_params(labelsize=11, colors=muted, length=0, pad=6)
        for spine in axis.spines.values():
            spine.set_color("#D5DFEC")
        axis.set_title(title, fontsize=14, loc="left", color=ink, fontweight="bold", pad=12)
        axis.set_xlabel(
            "Training crops  (thousands)" if by_samples else "Training minutes",
            color=muted,
            labelpad=8,
            fontsize=12,
        )
        if field == "patch_fid":
            axis.set_yscale("log")
            vals = [v[field] for v in series]
            ticks = [m * 10.0**i for i in range(-2, 4) for m in (1, 2, 5)]
            axis.set_yticks([x for x in ticks if 0.92 * min(vals) <= x <= 1.09 * max(vals)])
            axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            axis.tick_params(axis="y", which="minor", length=0, labelleft=False)
        if not by_samples:
            axis.set_xticks(sorted({p["minute"] for p in series}))
        for color, marker, record in zip(palette, ["o", "s", "D", "^", "v", "<"], records):
            points = record["points"]
            line = axis.plot(
                [p["samples"] / 1000 if by_samples else p["seconds"] / 60 for p in points],
                [p[field] for p in points],
                label=describe(record),
                color=color,
                marker=marker,
                linewidth=2.3,
                markersize=6.5,
            )[0]
            if j == 0:
                handles.append(line)
    figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.05, 0.867),
        ncol=2 if len(records) <= 4 else 3,
        frameon=False,
        labelcolor=ink,
        fontsize=11,
        columnspacing=3,
        handlelength=2,
    )
    bottom = figure.add_axes((0.052, 0.07, 0.895, 0.22))
    bottom.set_axis_off()
    positions = [0.002, 0.15, 0.265, 0.393, 0.515, 0.64, 0.76, 0.874, 0.992]
    titles = [
        "Run",
        "M params",
        "Updates",
        "Crops",
        "Crops/s",
        "Full patch_fid",
        "Full FID",
        "PSNR dB",
        "Save time",
    ]
    for column, title in enumerate(titles):
        bottom.text(
            positions[column],
            0.87,
            title,
            color=muted,
            fontsize=11.5,
            weight="bold",
            ha="right" if column else "left",
            transform=bottom.transAxes,
        )
    for i, record in enumerate(records):
        point = record["points"][-1]
        q = record["full"]
        data = [
            record["name"],
            f"{record['parameters'] / 1e6:.2f}",
            f"{point['steps']:,}",
            f"{point['samples']:,}",
            f"{point['samples'] / point['seconds']:.1f}",
            f"{q['patch_fid']:.4f}",
            f"{q['fid']:.4f}",
            f"{q['psnr']:.2f}",
            f"{sum(p['save_time'] for p in record['points']):.1f} s",
        ]
        y = 0.87 - (i + 1) * 0.84 / len(records)
        bottom.axhline(y + 0.63 * 0.84 / len(records), color="#D9E3EC", linewidth=0.8)
        for column, entry in enumerate(data):
            bottom.text(
                positions[column],
                y,
                entry,
                color=ink if column else palette[i],
                fontsize=12.5,
                weight="bold" if column in (0, 5) else "normal",
                ha="right" if column else "left",
                transform=bottom.transAxes,
            )
        if not by_samples:
            print(*data)
    figure.text(
        0.054,
        0.032,
        f"Full results at {minutes} minutes. {interval} The decay schedule follows time, so equal crop counts can have different learning rates."
        if by_samples
        else "The table uses all 1,000 Axis images at the end of training. Compare subset FID only within these curves. Saving intermediate weights counts against the timer.",
        color=muted,
        fontsize=11,
    )
    destination = PLOTS / f"training-{tag}{'-samples' if by_samples else ''}.png"
    figure.savefig(destination)
    plt.close(figure)
    print(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["measure", "plot"])
    parser.add_argument("names", nargs="+")
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    if args.action == "measure":
        for name in args.names:
            measure(name, args.count)
    else:
        plot(args.names, args.count, False)
        plot(args.names, args.count, True)


if __name__ == "__main__":
    main()
