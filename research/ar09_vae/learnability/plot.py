"""Write the live PNG curves and fixed-seed class grids for the DiT experiment."""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from common import DISPLAY, IMAGES, MINUTES, RESULTS, VAE_NAMES, VALIDATION
from metrics import REFERENCE

COLORS = ("#2453A1", "#C25127", "#087C67", "#874DA5")
INK = "#162942"
SUBTLE = "#4B5F73"
BACKGROUND = "#F5F7FA"


def plot_curves(records: dict, reference: dict, path: Path) -> None:
    latest = records[VAE_NAMES[0]]["points"][-1]
    figure = plt.figure(figsize=(14, 8), dpi=140, facecolor=BACKGROUND)
    figure.text(
        0.055,
        0.928,
        "How quickly does each DiT learn to generate images?",
        color=INK,
        fontsize=22,
        weight="bold",
    )
    caption = (
        f"Imagenette 128 × 128    /    {latest['samples']:,} samples per checkpoint    /    "
        f"22M DiT    /    {latest['steps']:,} matched updates so far    /    24 Euler steps, no guidance"
    )
    figure.text(0.055, 0.884, caption, color=SUBTLE, fontsize=12)
    canvas = figure.add_gridspec(
        2,
        2,
        width_ratios=(1.68, 1),
        left=0.07,
        bottom=0.155,
        right=0.964,
        top=0.744,
        hspace=0.55,
        wspace=0.17,
    )
    large = figure.add_subplot(canvas[:, 0])
    small = [figure.add_subplot(canvas[row, 1]) for row in range(2)]
    axes = [large] + small
    metrics = [
        ("fid", 1, "Generation FID   ↓"),
        ("kid", 1000, "KID × 1,000   ↓"),
        ("class_accuracy", 100, "Nearest-center class accuracy (%)   ↑"),
    ]
    for axis, (key, scale, title) in zip(axes, metrics, strict=True):
        axis.set_title(title, fontsize=14, weight="bold", color=INK, loc="left", pad=13)
        axis.set_facecolor("white")
        for spine in axis.spines.values():
            spine.set_color("#D6E0E9")
        axis.tick_params(colors=SUBTLE, labelsize=10, length=0, pad=7)
        axis.set_xlim(3.5, 31.5)
        axis.set_xticks(MINUTES)
        axis.grid(axis="y", color="#E5EBF2", linewidth=1)
        axis.set_axisbelow(True)
        for name, color in zip(VAE_NAMES, COLORS, strict=True):
            points = records[name]["points"]
            values = [point[key] * scale for point in points]
            axis.plot(
                [point["minute"] for point in points],
                values,
                "o-",
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1,
                linewidth=2.4,
                label=f"{DISPLAY[name]}   {values[-1]:.2f}",
                color=color,
            )
        if key == "fid":
            example = reference["real_train_to_validation_fid"]
            axis.axhline(example, linewidth=1.4, linestyle="--", color=SUBTLE)
            axis.text(
                0.02,
                example,
                f"Real train vs validation  {example:.2f}",
                color=SUBTLE,
                va="bottom",
                ha="left",
                fontsize=10,
                transform=axis.get_yaxis_transform(),
                bbox={"fc": "white", "ec": "none", "pad": 1},
            )
        axis.margins(y=0.12)
        if axis != small[0]:
            axis.set_xlabel("Training minutes", color=SUBTLE, labelpad=8)
    figure.legend(
        *large.get_legend_handles_labels(),
        loc="upper left",
        title=None,
        bbox_to_anchor=(0.045, 0.863),
        ncol=4,
        handlelength=2.0,
        columnspacing=2.25,
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    figure.text(
        0.055,
        0.038,
        "Legend values show the latest FID.  The dashed line compares independent real samples.  "
        "All four runs share training draws and sampling seeds.",
        color=SUBTLE,
        fontsize=10.5,
    )
    temporary = path.with_suffix(".tmp.png")
    figure.savefig(temporary)
    plt.close(figure)
    temporary.replace(path)


def comparison_sheet(
    records: dict,
    images: Path,
    minute: int,
    path: Path,
    rows: int = 2,
    title_override: str | None = None,
) -> None:
    names = json.loads((VALIDATION / "manifest.json").read_text())["classes"]
    left, top, size, gap = 200, 102, 128, 5
    stride = size + gap
    height = rows * stride + 11
    canvas = Image.new("RGB", (left + stride * 10 + 8, top + height * len(records)), BACKGROUND)
    pen = ImageDraw.Draw(canvas)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    semibold = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    small = ImageFont.truetype("DejaVuSans.ttf", 14)
    tag = f"{minute:02d}min" if minute else "roundtrip"
    title = f"Generated images after {minute} minutes" if minute else "Held-out reconstructions"
    if title_override:
        title = title_override
    description = (
        (
            "Same class and initial noise in each column and row position   /   "
            "24 Euler steps, no guidance"
        )
        if minute
        else "Same held-out input images in every group"
    )
    pen.text((16, 10), f"{title}   ·   Imagenette 128 × 128", font=bold, fill=INK)
    pen.text((16, 41), description, font=small, fill=SUBTLE)
    for index, name in enumerate(names):
        pen.text((left + size / 2 + index * stride, 81), name, font=small, anchor="mm", fill=INK)
    colors = (*COLORS, "#8B5515")
    for index, name in enumerate(records):
        color = colors[index % len(colors)]
        y = top + index * height
        point = records[name]["points"][-1] if minute else records[name]["roundtrip"]
        if minute:
            point = next(row for row in records[name]["points"] if row["minute"] == minute)
        folder = records[name].get("image_folder", images / name)
        with Image.open(folder / f"{tag}.png") as sheet:
            canvas.paste(sheet.crop((5, 74, 1330, 74 + rows * stride - gap)), (left, y))
        y += (rows * stride - gap) // 2
        pen.rounded_rectangle((14, y - 45, 19, y + 45), radius=3, fill=color)
        base, _, variant = DISPLAY.get(name, name).partition(" · ")
        if not variant and name != "flux2":
            variant = f"Class acc.  {point['class_accuracy']:.1%}"
        pen.text((31, y - 37), base, fill=color, font=bold)
        pen.text((31, y - 8), variant or "Reference VAE", font=small, fill=SUBTLE)
        pen.text((31, y + 20), f"FID  {point['fid']:.2f}", font=semibold, fill=INK)
    temporary = path.with_suffix(".tmp.png")
    canvas.save(temporary)
    temporary.replace(path)


def compare(root: Path, images: Path, minute: int) -> None:
    records = {name: json.loads((root / name / "metrics.json").read_text()) for name in VAE_NAMES}
    assert len({record["initial_sha256"] for record in records.values()}) == 1
    assert {record["points"][-1]["minute"] for record in records.values()} == {minute}
    for rows in zip(*(record["points"] for record in records.values()), strict=True):
        assert len({(p["steps"], p["draw"], p["training_seconds"]) for p in rows}) == 1
    reference = json.loads(REFERENCE.read_text())
    plot_curves(records, reference, images.parent / "dit-fid.png")
    comparison_sheet(records, images, minute, images.parent / f"dit-{minute:02d}min.png")
    if minute == MINUTES[0]:
        comparison_sheet(records, images, 0, images.parent / "dit-roundtrip.png")
    keys = (
        "minute",
        "training_seconds",
        "steps",
        "samples",
        "fid",
        "kid",
        "class_accuracy",
        "nearest_cosine",
        "nearest_p95",
        "above_09",
        "boundary_ratio",
        "boundary_vs_midpoint",
        "boundary_p95",
    )
    temporary = root / "curves.csv.tmp"
    with temporary.open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["vae", *keys])
        for name, record in records.items():
            for point in record["points"]:
                writer.writerow([name, *(point[key] for key in keys)])
    temporary.replace(root / "curves.csv")
    scores = [f"{name} {record['points'][-1]['fid']:.3f}" for name, record in records.items()]
    print(f"CHECKPOINT {minute:02d}min   " + "   ".join(scores), flush=True)


if __name__ == "__main__":
    compare(RESULTS, IMAGES / "dit", MINUTES[-1])
