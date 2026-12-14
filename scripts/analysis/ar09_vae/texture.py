"""Show fixed Axis details and separate changes in texture power from spatial agreement."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from fidelity import DESTINATION, SOURCE, image_folder

REGIONS = [
    (2, 104, 448, "Fur"),
    (6, 448, 380, "Scales"),
    (8, 324, 293, "Eye"),
    (13, 258, 149, "Rider"),
    (24, 648, 688, "Grass"),
]
SIZE = 160
EXPORT = DEV_DIRECTORY / "ar09_vae" / "images" / "texture"
LABELS = {"input": "Original", "flux2": "FLUX.2", "kvae": "KVAE 3.0"}
PAD = 14
WIDTH = 2 * SIZE + PAD


def load_crop(name: str, index: int, x: int, y: int) -> np.ndarray:
    """Load a single [S,S,3] uint8 RGB region from a saved 1024² roundtrip."""
    path = (SOURCE if name == "input" else image_folder(name)) / f"{index:04d}.png"
    with Image.open(path) as image:
        assert image.size == (1024, 1024)
        return np.array(image.convert("RGB").crop((x, y, x + SIZE, y + SIZE)))


def header(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    size: int = 20,
    bold: bool = False,
    anchor: str = "lm",
) -> None:
    font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    draw.text((x, y), text, font=font, fill="#f3f8fc" if bold else "#bad0de", anchor=anchor)


def sheet(names: list[str], show_error: bool, heading: str | None = None) -> None:
    columns = ["input", *names]
    width = 125 + WIDTH * len(columns)
    height = 154 + (WIDTH + 34) * len(REGIONS) + 33
    canvas = Image.new("RGB", (width, height), "#112132")
    draw = ImageDraw.Draw(canvas)
    tiles = []
    title = (
        "Signed color error at the same locations"
        if show_error
        else heading or "What changes when the texture loss increases?"
    )
    caption = (
        "Error is 128 + 8 × (decoded − original), clipped to RGB bytes. Gray means exact agreement."
        if show_error
        else "Each 160² crop is enlarged 2× with nearest neighbors. The caption below each reconstruction gives PSNR on that crop."
    )
    header(draw, 26, 34, title, 31, True)
    header(draw, width - 24, 34, "Axis v1   /   1024²   /   raw weights", 19, anchor="rm")
    header(draw, 26, 79, caption)
    for i, name in enumerate(columns):
        header(draw, 125 + i * WIDTH + SIZE, 125, LABELS.get(name, name), 21, True, "mm")
    for j, (index, x, y, label) in enumerate(REGIONS):
        top = 153 + j * (WIDTH + 34)
        header(draw, 15, top + 125, label, 20, True)
        header(draw, 15, top + 164, f"{index:04d}", 18)
        original = load_crop("input", index, x, y)
        for i, name in enumerate(columns):
            left = 125 + i * WIDTH
            raw = load_crop(name, index, x, y)
            delta = raw.astype(np.int16) - original
            if show_error and i:
                raw = np.clip(128 + delta * 8, 0, 255).astype(np.uint8)
            tile = np.repeat(np.repeat(raw, 2, axis=0), 2, axis=1)
            canvas.paste(Image.fromarray(tile), (left, top))
            tiles.append((left, top, tile))
            if i:
                mse = np.mean(np.square(delta.astype(np.float64) / 255))
                value = f"{-10 * np.log10(max(mse, 1e-14)):.2f} dB"
            else:
                value = f"x = {x}    y = {y}"
            header(draw, left + SIZE, top + 340, value, 18, anchor="mm")
    path = EXPORT / (("errors-" if show_error else "crops-") + "-".join(names) + ".png")
    canvas.save(path)
    with Image.open(path) as saved:
        array = np.array(saved)
    for x, y, tile in tiles:
        assert np.array_equal(array[y : y + 2 * SIZE, x : x + 2 * SIZE], tile)
    print(path, len(tiles), "verified")


def stats(name: str) -> dict[str, float]:
    row = json.loads((DESTINATION / f"{name}.json").read_text())[-1]
    assert row["lower"] == 0.375 and row["upper"] == 0.5
    power = row["power"]
    matched = row["transfer"] ** 2
    remaining = power - matched
    assert remaining >= -1e-8
    assert abs(row["relative_error"] - ((1 - row["transfer"]) ** 2 + remaining)) < 1e-7
    return dict(power=power, projected=matched, remaining=remaining, correlation=row["correlation"])


def chart(groups: list[tuple[str, list[tuple[str, float]]]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "results_30min.csv"
    results = {r["name"]: r for r in csv.DictReader(source.open())}
    groups = [
        (
            label,
            [
                (name, weight)
                for name, weight in series
                if results.get(name, {}).get("dit_fid_5min")
                and (DESTINATION / f"{name}.json").exists()
            ],
        )
        for label, series in groups
    ]
    figure, panels = plt.subplots(2, 3, figsize=(17, 10.8), dpi=132, facecolor="#f5f8fb")
    figure.subplots_adjust(
        top=0.795, left=0.064, right=0.975, bottom=0.133, wspace=0.23, hspace=0.40
    )
    figure.text(
        0.038,
        0.939,
        "Texture loss improves patch statistics at a cost to pixel fidelity",
        fontsize=23,
        weight="bold",
        color="#132941",
    )
    figure.text(
        0.038,
        0.896,
        "Local FLUX.2   /   30-minute training   /   horizontal axis shows the VGG Gram multiplier inside the 0.25 perceptual term",
        fontsize=13.5,
        color="#455b70",
    )
    measures = [
        ("patch_fid", "Axis patch_fid ↓"),
        ("fid", "Axis full-image FID ↓"),
        ("psnr", "Axis PSNR (dB) ↑"),
        ("dit_fid_5min", "Five-minute DiT FID ↓"),
        ("power", "Fine-detail power ratio"),
        ("correlation", "Fine-detail correlation ↑"),
    ]
    colors = ("#174d7f", "#678da9", "#bb5d23", "#dd9836")
    rows = []
    for j, (label, series) in enumerate(groups):
        if not series:
            continue
        data = [
            dict(
                {k: float(results[name][k]) for k, _ in measures[:4]},
                name=name,
                weight=weight,
                series=label,
                **stats(name),
            )
            for name, weight in series
        ]
        rows.extend(data)
        for axis, (key, title) in zip(panels.flat, measures, strict=True):
            axis.plot(
                [row["weight"] for row in data],
                [row[key] for row in data],
                color=colors[j],
                label=label,
                linewidth=2.3,
                marker=("o", "x", "s", "+")[j],
                ms=8,
                linestyle="--" if j % 2 else "-",
                zorder=3,
            )
    weights = sorted({row["weight"] for row in rows})
    for axis, (key, title) in zip(panels.flat, measures, strict=True):
        axis.set_xscale("log", base=2)
        axis.set_xticks(weights, [f"{w:g}" for w in weights])
        axis.tick_params(length=0, pad=6, colors="#233a53", labelsize=11)
        axis.grid(color="#e0e9f1")
        axis.set_title(title, loc="left", pad=12, color="#132941", weight="bold", fontsize=15)
        axis.margins(0.12, 0.16)
        for spine in axis.spines.values():
            spine.set_visible(False)
        if key == "power":
            axis.axhline(1.0, dashes=(4, 4), color="#536376", lw=1)
        if key == "dit_fid_5min":
            axis.axhline(float(results["flux2"][key]), dashes=(4, 4), color="#536376", lw=1)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        ncol=len(labels),
        loc="center",
        bbox_to_anchor=(0.5, 0.856),
        frameon=False,
        fontsize=12,
    )
    figure.text(
        0.038,
        0.061,
        "Axis v1 uses all 1,000 images for the top row. Fine detail uses luma at 0.375–0.5 cycles/pixel on the first 32 saved images.",
        fontsize=12,
        color="#455b70",
    )
    figure.text(
        0.038,
        0.028,
        "Dashed reference lines indicate generation FID for released FLUX.2 on Imagenette and matched source power for fine detail.",
        fontsize=12,
        color="#455b70",
    )
    figure.savefig(EXPORT / "texture-sweep.png")
    plt.close(figure)
    with (EXPORT / "texture-sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            row["name"],
            *(round(row[k], 4) for k in ("power", "projected", "remaining", "correlation")),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["flux2", "0074", "0093", "0102", "0103"])
    parser.add_argument("--heading", help="Describe the model comparison in the clean crop sheet.")
    args = parser.parse_args()
    EXPORT.mkdir(parents=True, exist_ok=True)
    sheet(args.models, False, args.heading)
    sheet(args.models, True)
    chart(
        [
            (
                "Unaligned, seed 0",
                [
                    ("0092", 0.15),
                    ("0074", 0.3),
                    ("0093", 0.6),
                    ("0102", 1.2),
                    ("0103", 2.4),
                    ("0124", 4.8),
                ],
            ),
            ("Unaligned, seed 1", [("0101", 0.3), ("0100", 0.6), ("0111", 2.4)]),
            ("FLUX.2 target, seed 0", [("0075", 0.3), ("0104", 0.6), ("0105", 1.2), ("0106", 2.4)]),
            ("FLUX.2 target, seed 1", [("0107", 0.3)]),
        ]
    )


if __name__ == "__main__":
    main()
