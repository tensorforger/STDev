"""Plot photo learnability with inactive padding, side noise and a learned side velocity."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from compare import ACCENT, BACKGROUND, DESTINATION, INK, MUTED, font

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba"
REFERENCE = RESEARCH_OUTPUTS_DIRECTORY / "ar10_rgba" / "learnability" / "photo"
BUDGET = 15136
ORANGE = "#f5ba73"
BLUE = "#87bfff"
GRID = "#324862"
LABELS = {
    "rgb": "RGB only",
    "mask": "Keep zero, RGB loss",
    "inert": "Keep zero, all targets",
    "input": "Noise, RGB loss",
    "light": "Noise, 1% alpha weight",
    "medium": "Noise, 10% alpha weight",
    "full": "Noise, full alpha weight",
}


def read(folder: Path) -> dict:
    return json.loads((folder / "metrics.json").read_text())


def series(seed: int, width: int, extended: bool) -> list[dict]:
    rows = []
    trunk = None
    dataset = None
    reference = {}
    for policy in ("rgb", "full") if extended else LABELS:
        if extended:
            record = read(OUT / "dit_padding" / str(seed) / f"w{width}-{policy}-1-2-4")
        elif policy == "rgb":
            record = read(REFERENCE / str(seed) / "full")
        elif policy in ("mask", "full"):
            suffix = "mask" if policy == "mask" else "diffuse"
            record = read(OUT / "padded_training" / str(seed) / ("padded16-" + suffix))
        else:
            record = read(OUT / "dit_padding" / str(seed) / f"w{width}-{policy}-1")
        training = record["training"]
        metadata = record.get("settings", record)
        assert metadata["seed"] == seed and not metadata["smoke"] and metadata["hff"] is None
        assert metadata["posterior"] == "mean" and metadata["task"] == "photo"
        trunk = trunk or training["trunk"]
        assert training["trunk"] == trunk and training["batch"] == 192
        hashes = tuple(record["data"][k] for k in ("train_sha256", "test_sha256"))
        dataset = dataset or hashes
        assert dataset == hashes
        if policy != "rgb":
            assert record["data"]["constant"] == list(range(32, 48))
        for key, point in training["points"].items():
            if key == "timed":
                continue
            reference.setdefault(point["steps"], point["draw"])
            assert reference[point["steps"]] == point["draw"]
            mode = {"inert": "clamped", "input": "analytic"}.get(policy, "default")
            score = record["results"][key]
            if key != "matched":
                score = score[mode]
            assert (
                score["samples"] == 3925 and score["sampling_seed"] == 810 and score["steps"] == 24
            )
            metrics = score["denoising"]["0.5"]
            rows.append(
                dict(
                    policy=policy,
                    seed=seed,
                    width=width,
                    parameters=training["parameters"],
                    steps=point["steps"],
                    seconds=point["seconds"],
                    fid=score["fid"],
                    kid=score["kid"],
                    accuracy=score["class_accuracy"],
                    rgb=metrics["first32"],
                    alpha=metrics.get("extra"),
                )
            )
    return rows


class Canvas:
    """Shared presentation for the two matched-update comparisons."""

    def __init__(self, width: int, height: int) -> None:
        self.canvas = Image.new("RGB", (width, height), BACKGROUND)
        self.pen = ImageDraw.Draw(self.canvas)

    def label(
        self,
        x: int,
        y: int,
        text: str,
        size: int = 20,
        color: str = INK,
        bold: bool = False,
        anchor: str = "lm",
    ) -> None:
        self.pen.text((x, y), text, fill=color, font=font(size, bold), anchor=anchor)

    def save(self, name: str, rows: list[dict]) -> None:
        root = OUT / "padding_summary"
        root.mkdir(exist_ok=True, parents=True)
        DESTINATION.mkdir(exist_ok=True, parents=True)
        self.canvas.save(DESTINATION / f"{name}.png")
        (root / f"{name}.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


def controls() -> None:
    rows = series(910, 384, False)
    graph = Canvas(1536, 874)
    label = graph.label
    label(52, 55, "Do extra zero channels cost RGB quality?", 40, INK, True)
    label(
        54,
        116,
        "Every run uses the same RGB latents. Each 48-channel run appends 16 clean zeros before training.",
        22,
        MUTED,
    )
    label(
        54,
        160,
        "The flow model sees either those zeros or independent Gaussian noise scaled by the timestep.",
        21,
        MUTED,
    )
    label(56, 224, "DiT training", 19, ACCENT, True)
    label(424, 224, "Photo FID   ↓", 19, ACCENT, True)
    for x, title in [(1075, "KID  ↓"), (1192, "Class  ↑"), (1338, "RGB MSE"), (1480, "Alpha MSE")]:
        label(x, 224, title, 18, MUTED, True, "rm")
    low = np.floor(min(r["fid"] for r in rows) - 1)
    high = np.ceil(max(r["fid"] for r in rows) + 1)

    def project(x: float) -> int:
        return int(435 + (x - low) / (high - low) * 486)

    for x in range(int(low), int(high) + 1, 2):
        label(project(x), 262, str(x), 16, MUTED, False, "mm")
    for index, row in enumerate(rows):
        y = 310 + index * 61
        color = ACCENT if index <= 2 else BLUE if index == 3 else ORANGE
        graph.pen.rounded_rectangle(
            (40, y - 28, 1496, y + 28), radius=6, fill="#192d3e" if index % 2 == 0 else "#152637"
        )
        label(58, y, LABELS[row["policy"]], 20, INK, index in (0, 6))
        graph.pen.line(
            (project(rows[0]["fid"]), y - 27, project(rows[0]["fid"]), y + 27),
            fill="#769baf",
            width=2,
        )
        x = project(row["fid"])
        graph.pen.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color)
        label(x + 17, y, f"{row['fid']:.2f}", 20, color, True)
        label(1075, y, f"{row['kid']:.4f}", 19, INK, False, "rm")
        label(1192, y, f"{row['accuracy']:.1%}", 19, INK, False, "rm")
        label(1338, y, f"{row['rgb']:.4f}", 19, INK, False, "rm")
        text = "—" if row["alpha"] is None else f"{row['alpha']:.5f}"
        label(1480, y, text, 19, INK, False, "rm")
    label(
        54,
        758,
        "RGB loss with noisy padding uses the exact alpha velocity at sampling. MSE is measured halfway along the flow.",
        18,
        MUTED,
    )
    label(
        54,
        795,
        "Imagenette 128²   ·   3,925 photos   ·   0133 VAE means   ·   22M DiT   ·   15,136 updates   ·   training seed 910",
        18,
        MUTED,
    )
    label(
        54,
        832,
        "EMA and 24 Euler steps with shared RGB noise. No guidance or HFF. Lower FID and KID are better.",
        18,
        MUTED,
    )
    graph.save("padding-controls", rows)


def scale() -> None:
    widths = (384, 576)
    seeds = (910, 911)
    rows = [row for width in widths for seed in seeds for row in series(seed, width, True)]
    chart = Canvas(1540, 936)
    label = chart.label
    label(55, 57, "Does the cost of diffusing 16 zero channels shrink?", 37, INK, True)
    label(
        56,
        115,
        "Mean photo FID across two training seeds. Small dots show each seed. Lower is better.",
        21,
        MUTED,
    )
    label(55, 168, "●   RGB only", 20, ACCENT, True)
    label(290, 168, "●   RGB with noise and loss on 16 padded channels", 20, ORANGE, True)
    low = int(min(row["fid"] for row in rows) // 10) * 10 - 5
    high = int(max(row["fid"] for row in rows) // 10) * 10 + 12

    def project(value: float) -> int:
        return round(661 - (value - low) / (high - low) * 381)

    for i, width in enumerate(widths):
        left = 55 + i * 755
        series_rows = [r for r in rows if r["width"] == width]
        params = series_rows[0]["parameters"] / 1e6
        label(left, 232, f"{params:.0f}M parameters   ·   width {width}", 25, INK, True)
        for v in range(low + 5, high, 10):
            y = project(v)
            label(left + 46, y, str(v), 17, MUTED, False, "rm")
            chart.pen.line((left + 60, y, left + 672, y), fill=GRID, width=1)
        means = {}
        for policy in ("rgb", "full"):
            color = ACCENT if policy == "rgb" else ORANGE
            points = []
            for j, multiplier in enumerate((1, 2, 4)):
                x = left + 127 + j * 235
                vals = [
                    r["fid"]
                    for r in series_rows
                    if r["policy"] == policy and r["steps"] == multiplier * BUDGET
                ]
                assert len(vals) == 2
                mean = float(np.mean(vals))
                means[(policy, multiplier)] = mean
                y = project(mean)
                points.append((x, y))
                for k, v in enumerate(vals):
                    vx = x + (-14 if k == 0 else 14)
                    vy = project(v)
                    chart.pen.ellipse((vx - 3, vy - 3, vx + 3, vy + 3), fill=color)
                chart.pen.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)
                label(
                    x, y + (-27 if policy == "full" else 27), f"{mean:.1f}", 18, color, True, "mm"
                )
                if policy == "full":
                    label(x, 704, f"{multiplier * BUDGET:,}", 18, INK, True, "mm")
                    gap = mean - means[("rgb", multiplier)]
                    label(x, 752, f"{gap:+.2f}", 20, ORANGE, True, "mm")
            chart.pen.line(points, fill=color, width=3)
        label(left + 45, 752, "Δ", 19, MUTED, True, "rm")
    label(
        55,
        815,
        "Each column compares equal optimizer updates, batch 192 and identical image and RGB noise draws within a seed.",
        19,
        MUTED,
    )
    label(
        55,
        856,
        "Δ is the FID difference from RGB only. A positive value means the extra flow task reduced photo quality.",
        19,
        MUTED,
    )
    label(
        55,
        898,
        "Imagenette 128²   ·   3,925 photos   ·   0133 VAE   ·   8 blocks   ·   seeds 910, 911   ·   EMA   ·   24 Euler steps   ·   no guidance or HFF",
        18,
        MUTED,
    )
    chart.save("padding-scale", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", action="store_true")
    args = parser.parse_args()
    if args.scale:
        scale()
    else:
        controls()


if __name__ == "__main__":
    main()
