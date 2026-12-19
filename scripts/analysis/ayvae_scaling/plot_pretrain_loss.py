"""Plot online training loss and the separate fixed-bank check against the sizing fits."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stdev.pipelines.ayvae.cache import read_rows
from stdev.pipelines.ayvae.pretrain.config import RUN, TRAIN_SECONDS, read_json, write_json
from stdev.pipelines.ayvae.scaling import DATA
from stdev.training.run_paths import training_run_paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit import OUT, predict
from pretrain_loss import DESTINATION, compare


def training(step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate each log interval by the actual increase in cumulative token count."""
    rows = []
    with (training_run_paths(RUN).logs / "metrics.jsonl").open() as file:
        for line in file:
            record = json.loads(line)
            rows.append(record)
            if record["step"] == step:
                break
    if not rows or rows[-1]["step"] != step or rows[-1]["rollbacks"]:
        raise ValueError("Expected a continuous training history through the last snapshot")
    hours = np.array([r["seconds"] for r in rows]) / 3600
    tokens = np.array([r["tokens"] for r in rows])
    weights = np.diff(tokens, prepend=0)
    loss = np.array([r["train/loss"] for r in rows])
    if np.any(weights <= 0) or not np.isfinite(loss).all():
        raise ValueError("Invalid loss history")
    return hours, tokens, hours - np.diff(hours, prepend=0) / 2, loss


def plot(points: list[dict]) -> None:
    if not points:
        raise ValueError("Run pretrain_loss.py on the saved production snapshots first")
    last = points[-1]
    hours, tokens, centers, loss = training(last["step"])
    increments = np.diff(tokens, prepend=0)

    def average(start: float, end: float) -> float:
        selected = (centers >= start) & (centers < end)
        return float(np.average(loss[selected], weights=increments[selected]))

    end = hours[-1]
    if tokens[-1] != last["tokens"] or end < 4:
        raise ValueError("Check the snapshot token count and supply at least four active hours")
    histogram = np.arange(int(end) + 1)
    hourly = [average(i, i + 1) for i in histogram[:-1]]
    recent = average(end - 1, end)
    width = 1 / 6
    boundaries = np.arange(width, end, width)
    short = [average(t - width, t) for t in boundaries]
    sample = hours >= 1
    smoothed = [average(t - 1, t) for t in hours[sample]]
    rows = read_rows(DATA / "validation.jsonl")
    latest = np.load(DESTINATION / f"raw_{last['step']:09d}.npy")
    changes = []
    for point in points[:-1]:
        earlier = np.load(DESTINATION / f"raw_{point['step']:09d}.npy")
        changes.append(
            dict(
                from_step=point["step"],
                expected_change=last["projected"]["main"] - point["projected"]["main"],
                **compare(earlier, latest, rows),
            )
        )
    summary = dict(
        step=last["step"],
        active_hours=end,
        tokens=int(tokens[-1]),
        hourly_velocity_mse=hourly,
        trailing_hour=recent,
        validation=points,
        changes_to_latest=changes,
    )
    prefix = DESTINATION / f"trajectory_{last['step']:09d}"
    write_json(prefix.with_suffix(".json"), summary)
    ink, muted = "#152d43", "#516577"
    teal, orange, blue = "#007868", "#b75210", "#3254a0"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": muted, "font.size": 10})
    figure, (online, validation) = plt.subplots(1, 2, figsize=(12.8, 5.8))
    figure.subplots_adjust(top=0.74, bottom=0.22, left=0.065, right=0.972, wspace=0.2)
    figure.text(0.065, 0.91, "Steppe–AyVAE   /   Pretrain loss", size=19, weight="bold")
    figure.text(
        0.065,
        0.85,
        f"502M parameters     •     {end:.2f} active hours     •     "
        f"{tokens[-1] / 1e9:.2f}B tokens     •     Step {last['step']:,}",
        color=muted,
        size=11,
    )
    for axis in (online, validation):
        axis.spines[["right", "top", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#aab6c1")
        axis.tick_params(length=0, pad=6, colors=muted)
        axis.grid(axis="y", color="#dae1e7", lw=0.8)
        axis.set_axisbelow(True)
        axis.set_xlabel("Active hours", labelpad=7)
        axis.set_ylabel("Velocity MSE  ↓", labelpad=8)
    online.set_title("Online training after warmup", loc="left", pad=12, weight="bold")
    start = 0.05 * TRAIN_SECONDS / 3600
    zoom = boundaries - width / 2 >= start
    visible = hours >= start
    online.plot(
        (boundaries - width / 2)[zoom],
        np.array(short)[zoom],
        color="#96b4cb",
        label="10 min mean",
        lw=1.45,
    )
    online.plot(
        hours[visible],
        np.array(smoothed)[hours[sample] >= start],
        color=blue,
        lw=2.4,
        label="Trailing hour",
    )
    online.scatter(end, recent, s=36, color=blue, zorder=4)
    online.set_xlim(start, end * 1.045)
    online.margins(y=0.13)
    online.legend(framealpha=1, edgecolor="none", loc="upper right")
    validation.set_title("Fixed validation on 1,024 RGBA pairs", loc="left", pad=12, weight="bold")
    scenarios = read_json(OUT / "fit.json")["scenarios"]
    for name, color, label in [
        ("main", orange, "Main sizing fit"),
        ("late", muted, "Fit from minute 15"),
    ]:
        estimate = predict(
            np.array(scenarios[name]["parameters"]),
            np.asarray(last["parameters"] / 1e6),
            tokens[sample] / 1e9,
            hours[sample] * 3600 / TRAIN_SECONDS,
        )
        validation.plot(hours[sample], estimate, color=color, ls="--", lw=1.6, label=label)
    times = [p["seconds"] / 3600 for p in points]
    errors = [p["loss"] for p in points]
    validation.scatter(
        times,
        errors,
        color=teal,
        s=58,
        edgecolors="white",
        linewidths=0.7,
        zorder=4,
        label="Raw snapshots",
    )
    for i, point in enumerate(points[-5:]):
        hour = f"{point['seconds'] / 3600:.2f}".rstrip("0").rstrip(".")
        y = 0.93 - 0.069 * i
        for x, align, label in [
            (0.37, "right", hour + " h"),
            (0.405, "left", f"{point['loss']:.4f}"),
        ]:
            validation.text(
                x,
                y,
                label,
                transform=validation.transAxes,
                color=teal,
                fontsize=9.5,
                ha=align,
                va="center",
                weight="bold" if point is last else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
            )
    validation.margins(y=0.2)
    validation.set_xlim(0, end * 1.1)
    validation.legend(framealpha=1, edgecolor="none", loc="upper right")
    figure.text(
        0.065,
        0.08,
        f"First hour {hourly[0]:.4f}     •     Latest hour {recent:.4f}",
        color=blue,
        weight="bold",
    )
    figure.text(
        0.065,
        0.038,
        "Means weight each interval by the number of target tokens.",
        color=muted,
        size=9.5,
    )
    figure.text(
        0.558, 0.08, "Paired draws with identical noise and HFF masks", color=teal, weight="bold"
    )
    figure.text(
        0.558, 0.038, "Dashed lines extrapolate from eight one-hour runs.", color=muted, size=9.5
    )
    figure.savefig(prefix.with_suffix(".png"), dpi=165)
    print(prefix.with_suffix(".png"))


if __name__ == "__main__":
    plot([read_json(path) for path in sorted(DESTINATION.glob("raw_*.json"))])
