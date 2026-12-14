"""Audit 8-bit scores across models, export full-resolution PNGs and plot the transfer matrix."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from stdev.paths import DEV_DIRECTORY

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from worst_case import BASE, LABELS, LIMIT, MODELS, PHOTOS, read_image, store_image
from worst_transfer import errors, read_candidates

DARK = "#112132"
MUTED = "#b5cada"
MODES = ("free", "repeat8", *PHOTOS)


def name_label(name: str) -> str:
    return LABELS.get(name, name)


class Sheet:
    """PNG contact sheet with pixel-aligned tiles."""

    def __init__(self, width: int, height: int) -> None:
        self.canvas = Image.new("RGB", (width, height), DARK)
        self.pen = ImageDraw.Draw(self.canvas)
        self.tiles = []

    def text(
        self, x: int, y: int, text: str, size: int = 19, bold: bool = False, anchor: str = "lm"
    ) -> None:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        self.pen.text((x, y), text, anchor=anchor, fill="#f3f8fc" if bold else MUTED, font=font)

    def paste(self, x: int, y: int, pixels: torch.Tensor) -> None:
        """Place [3,S,S] RGB bytes at 256² with exact nearest-neighbor enlargement."""
        assert pixels.dtype == torch.uint8 and 256 % pixels.shape[-1] == 0
        data = pixels.permute(1, 2, 0).numpy()
        tile = Image.fromarray(data).resize((256, 256), Image.Resampling.NEAREST)
        self.canvas.paste(tile, (x, y))
        self.tiles.append((x, y, np.array(tile)))

    def save(self, path: Path) -> None:
        self.canvas.save(path)
        got = np.asarray(Image.open(path))
        for x, y, tile in self.tiles:
            assert np.array_equal(got[y : y + 256, x : x + 256], tile)
        print(path, len(self.tiles), "verified tiles")


def display_change(x: torch.Tensor, y: torch.Tensor, multiplier: int) -> torch.Tensor:
    """From two [3,S,S] RGB byte images to signed change around gray, clipped to bytes."""
    return ((y.int() - x.int()) * multiplier + 128).clamp(0, 255).byte()


class Results:
    def __init__(self, tag: str, names: list[str]) -> None:
        self.root = BASE / tag
        self.names = names
        self.export = DEV_DIRECTORY / "ar09_vae" / "images" / "worst-case" / tag
        self.measurements = self.root / "measurements"
        self.export.mkdir(parents=True, exist_ok=True)
        self.records, self.inputs = read_candidates(self.root, names)
        self.size = self.records[names[0]]["size"]
        self.steps = self.records[names[0]]["steps"]
        self.matrices = {}
        for name in names:
            record = json.loads((self.measurements / name / "scores.json").read_text())
            assert record["target"] == name and record["scores"].keys() == self.inputs.keys()
            self.matrices[name] = record["scores"]

    def key(self, name: str, mode: str) -> str:
        return self.records[name]["free"] if mode == "free" else mode

    def row(self, name: str, target: str, mode: str) -> dict:
        return self.matrices[target][name][self.key(name, mode)]

    def output(self, name: str, target: str, mode: str) -> torch.Tensor:
        """Retrieve an independently recomputed uint8 RGB [3,S,S] reconstruction."""
        key = self.key(name, mode)
        return read_image(self.measurements / target / f"{name}_{key}.png")

    def verify(self) -> None:
        rows = []
        worst = []
        for target in self.names:
            for name, variants in self.inputs.items():
                for key, source in variants.items():
                    scores = self.row(name, target, key)
                    if key.endswith("_shuffled") and key.removesuffix("_shuffled") in PHOTOS:
                        matched = self.row(name, target, key.removesuffix("_shuffled"))
                        assert matched["input_max"] == scores["input_max"] <= LIMIT
                        assert abs(matched["input_rms"] - scores["input_rms"]) < 1e-10
                    recovered = self.output(name, target, key)
                    actual = errors(source, recovered)
                    assert all(abs(actual[k] - scores[k]) < 1.0e-10 for k in actual)
                    rows.append(
                        dict(
                            source=name,
                            target=target,
                            case=key,
                            selected_free=name != "control" and self.records[name]["free"] == key,
                            **scores,
                        )
                    )
            folder = self.export / target
            folder.mkdir(exist_ok=True, parents=True)
            for mode in MODES:
                x = self.inputs[target][self.key(target, mode)]
                y = self.output(target, target, mode)
                store_image(folder / f"{mode}.png", x)
                store_image(folder / f"{mode}_decoded.png", y)
                if mode in PHOTOS:
                    clean = self.inputs["control"]["clean_" + mode]
                    store_image(folder / f"{mode}_original.png", clean)
                    store_image(
                        folder / f"{mode}_clean_decoded.png",
                        self.output("control", target, "clean_" + mode),
                    )
            print(
                target,
                "free",
                self.key(target, "free"),
                "MSE, core MSE, 8px share, binary MSE, repeated MSE, photo dB, circuit dB",
            )
            free = self.row(target, target, "free")
            values = [
                free["mse"],
                free["core_mse"],
                free["period8_fraction"],
                self.row("control", target, "binary")["mse"],
                self.row(target, target, "repeat8")["mse"],
                *[self.row(target, target, key)["psnr"] for key in PHOTOS],
            ]
            print(target, *(round(x, 5) for x in values))
            strongest = max((r for r in rows if r["target"] == target), key=lambda r: r["mse"])
            worst.append(strongest)
            source = strongest["source"]
            key = strongest["case"]
            store_image(folder / "max.png", self.inputs[source][key])
            store_image(folder / "max_decoded.png", self.output(source, target, key))
        keys = list(dict.fromkeys(key for entry in rows for key in entry))
        with (self.export / "results.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        with (self.export / "maxima.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=keys)
            writer.writeheader()
            writer.writerows(worst)
        print(
            "replay",
            max(abs(entry.get("replay_delta", 0)) for entry in rows),
            "checked",
            len(rows),
            "pairs",
        )

    def gallery(self, mode: str) -> None:
        title = "Unrestricted RGB search" if mode == "free" else "Repeating 8 × 8 RGB tile"
        rows = (len(self.names) + 1) // 2
        sheet = Sheet(1150, rows * 348 + 174)
        sheet.text(22, 33, title, 29, True)
        sheet.text(
            1128, 33, f"{self.size}² RGB   /   {self.steps} projected steps", 18, False, "rm"
        )
        sheet.text(
            22,
            76,
            "Left in each pair is the optimized input. Right is its reconstruction. Higher MSE means more error.",
            18,
        )
        for i, name in enumerate(self.names):
            left = 22 + 568 * (i % 2)
            top = 148 + 348 * (i // 2)
            row = self.row(name, name, mode)
            sheet.text(left, top - 23, name_label(name), 23, True)
            sheet.text(
                left + 522,
                top - 23,
                f"MSE {row['mse']:.4f}    /    {row['psnr']:.2f} dB",
                19,
                False,
                "rm",
            )
            image = self.inputs[name][self.key(name, mode)]
            sheet.paste(left, top, image)
            sheet.paste(left + 266, top, self.output(name, name, mode))
            key = self.key(name, mode)
            step = self.records[name]["results"][key]["step"]
            if mode == "free":
                caption = (
                    f"Best step {step}   /   Repeating 8 px component {row['period8_fraction']:.1%}"
                )
            else:
                caption = f"Best step {step}   /   Center MSE {row['core_mse']:.4f}"
            sheet.text(left, top + 280, caption, 16)
        sheet.text(
            22,
            rows * 348 + 140,
            "Scores use 8-bit input and clipped 8-bit output in [0,1]. These are examples found by search. Larger errors may exist.",
            16,
        )
        sheet.save(self.export / f"{mode}.png")

    def arrangement(self) -> None:
        figure, panels = plt.subplots(2, 2, figsize=(16, 11), dpi=135, facecolor="#f5f8fb")
        figure.subplots_adjust(
            left=0.098, right=0.966, bottom=0.115, top=0.816, wspace=0.28, hspace=0.32
        )
        figure.text(
            0.044,
            0.941,
            "How much does pixel arrangement matter?",
            fontsize=23,
            weight="bold",
            color="#132941",
        )
        figure.text(
            0.044,
            0.896,
            "Roundtrip RGB RMS error in byte levels. The photo controls have exactly the same RGB changes, reassigned to other pixels.",
            fontsize=13,
            color="#455b70",
        )
        y = np.arange(len(self.names))
        titles = (
            "Unrestricted RGB",
            "Repeating 8 × 8 tile",
            "Axis 0350   /   ±8 levels",
            "Axis 0841   /   ±8 levels",
        )
        entries = (
            ("shuffled", "Permuted", "#839bac", "o"),
            ("shift1", "Shift by 1 px", "#eaa738", "v"),
            ("shift8", "Shift by 8 px", "#148a83", "^"),
            ("self", "Optimized", "#ac2549", "o"),
        )
        for axis, mode, title in zip(panels.flat, MODES, titles, strict=True):
            xs = []
            for key, label, color, shape in entries:
                if key.startswith("shift") and mode != "free":
                    continue
                if key == "self":
                    key = mode
                elif key == "shuffled" and mode != "free":
                    key = f"{mode}_shuffled"
                x = np.array([self.row(name, name, key)["rms"] for name in self.names])
                xs.append(x)
                axis.scatter(
                    x,
                    y,
                    color=color,
                    marker=shape,
                    s=68,
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=3,
                    label=label,
                )
            axis.hlines(y, np.min(xs, 0), np.max(xs, 0), color="#c0cfda", lw=2, zorder=1)
            for i, value in enumerate(xs[-1]):
                axis.annotate(
                    f"{value:.1f}",
                    (max(column[i] for column in xs), i),
                    (8, 0),
                    textcoords="offset points",
                    va="center",
                    color="#ac2549",
                    weight="bold",
                )
            axis.set_yticks(y, [name_label(n) for n in self.names])
            axis.set_ylim(len(y) - 0.5, -0.5)
            lower, upper = np.min(xs), np.max(xs)
            span = max(upper - lower, 1)
            axis.set_xlim(max(0, lower - span * 0.06), upper + span * 0.15)
            axis.tick_params(length=0, pad=6, colors="#233a53", labelsize=10)
            axis.grid(axis="x", color="#e1e9ee")
            axis.set_title(title, loc="left", fontsize=14, weight="bold", color="#132941", pad=10)
            for spine in axis.spines.values():
                spine.set_visible(False)
        panels[0, 0].legend(
            ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(-0.155, 1.095), fontsize=12
        )
        figure.text(
            0.044,
            0.042,
            "Higher is worse. Labels give the optimized value. Shifts wrap the input diagonally. For repeating patterns, permutation occurs inside one tile.",
            color="#455b70",
            fontsize=12,
        )
        figure.savefig(self.export / "spatial.png")
        plt.close(figure)

    def photograph(self, mode: str) -> None:
        name_label_photo = (
            "Axis 0350   /   Portrait" if mode == "portrait" else "Axis 0841   /   Circuit traces"
        )
        sheet = Sheet(1490, 278 * len(self.names) + 182)
        sheet.text(22, 32, name_label_photo, 29, True)
        sheet.text(
            1468,
            32,
            f"{self.size}² RGB   /   maximum input change ±{LIMIT} byte levels",
            19,
            False,
            "rm",
        )
        sheet.text(
            22,
            76,
            "PSNR compares each input with its own decode. The final column shows how the decoder output changed. Gray is unchanged.",
            18,
        )
        for col, text in enumerate(
            ("Original", "Optimized", "Clean decode", "New decode", "Output change ×4")
        ):
            sheet.text(149 + col * 265 + 128, 119, text, 19, True, "mm")
        for i, name in enumerate(self.names):
            y = 145 + i * 278
            base = self.output("control", name, "clean_" + mode)
            result = self.output(name, name, mode)
            clean = self.row("control", name, "clean_" + mode)
            attacked = self.row(name, name, mode)
            sheet.text(15, y + 69, name_label(name), 21, True)
            sheet.text(15, y + 105, "PSNR (dB)", 16)
            sheet.text(15, y + 134, f"{clean['psnr']:.2f} → {attacked['psnr']:.2f}", 16, True)
            sheet.text(15, y + 175, "RMS change", 15)
            sheet.text(15, y + 200, f"{attacked['output_rms']:.2f} levels", 15)
            sequence = [
                self.inputs["control"]["clean_" + mode],
                self.inputs[name][mode],
                base,
                result,
                display_change(base, result, 4),
            ]
            for j, item in enumerate(sequence):
                sheet.paste(149 + j * 265, y, item)
        sheet.save(self.export / f"{mode}.png")

    def matrix(self) -> None:
        figure, panels = plt.subplots(2, 2, figsize=(17, 15.2), dpi=140, facecolor="#f5f8fb")
        figure.subplots_adjust(
            left=0.085, right=0.974, bottom=0.092, top=0.858, wspace=0.24, hspace=0.33
        )
        figure.text(
            0.043,
            0.948,
            "How much of the error transfers to another VAE?",
            fontsize=23,
            weight="bold",
            color="#132941",
        )
        figure.text(
            0.043,
            0.91,
            "Rows identify the VAE used to optimize the image. Columns identify the VAE used to reconstruct it. Each cell gives RGB RMS error in byte levels.",
            fontsize=13,
            color="#455b70",
        )
        descriptions = (
            "Unrestricted RGB",
            "Repeating 8 × 8 tile",
            "Axis 0350   /   ±8 levels",
            "Axis 0841   /   ±8 levels",
        )
        baselines = ("binary", "repeat8", "clean_portrait", "clean_circuit")
        for axis, mode, title, baseline in zip(
            panels.flatten(), MODES, descriptions, baselines, strict=True
        ):
            table = [[self.row("control", target, baseline)["rms"] for target in self.names]]
            for source in self.names:
                table.append([self.row(source, target, mode)["rms"] for target in self.names])
            values = np.array(table)
            heat = axis.imshow(
                values, cmap="YlOrRd", aspect="auto", vmin=values.min(), vmax=values.max()
            )
            for y, row in enumerate(table):
                for x, value in enumerate(row):
                    color = "#fff9ee" if heat.norm(value) > 0.58 else "#251f28"
                    axis.text(
                        x,
                        y,
                        f"{value:.1f}",
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=9.6,
                        weight="bold" if y == x + 1 else "normal",
                    )
                    if y == x + 1:
                        axis.add_patch(
                            plt.Rectangle(
                                (x - 0.48, y - 0.48),
                                0.96,
                                0.96,
                                edgecolor="#112132",
                                facecolor="none",
                                lw=1.5,
                            )
                        )
            axis.axhline(0.5, color="#132941", lw=1.35)
            labels = [name_label(n) for n in self.names]
            axis.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
            first = {"binary": "Binary RGB", "repeat8": "Random tile"}.get(baseline, "Original")
            axis.set_yticks(np.arange(len(labels) + 1), [first, *labels])
            axis.tick_params(length=0, pad=6, colors="#233a53", labelsize=9.5)
            axis.set_title(title, loc="left", pad=12, color="#132941", weight="bold", fontsize=14)
            for spine in axis.spines.values():
                spine.set_visible(False)
        figure.text(
            0.043,
            0.029,
            "Higher is worse. Each panel has its own color range. Outlined entries are the target models. The top row is a common control.",
            color="#455b70",
            fontsize=12,
        )
        figure.savefig(self.export / "transfer.png")
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--tag", default="rgb256")
    args = parser.parse_args()
    assert args.tag.replace("_", "").isalnum()
    results = Results(args.tag, list(args.models))
    results.verify()
    results.matrix()
    results.arrangement()
    for mode in ("free", "repeat8"):
        results.gallery(mode)
    for mode in PHOTOS:
        results.photograph(mode)


if __name__ == "__main__":
    main()
