"""Measure how reconstruction error of a fixed optimized image varies with translation."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import decode, encode
from worst_case import BASE, LABELS, MODELS, as_bytes, load, read_image, stimuli
from worst_transfer import errors

DIRECTIONS = {"horizontal": (0, 1), "vertical": (1, 0), "diagonal": (1, 1)}
CASES = ("free", "portrait", "clean")


@torch.inference_mode()
def measure(folder: Path, name: str, device: str, batch: int) -> None:
    base = folder / "sources" / name
    params = json.loads((base / "scores.json").read_text())
    assert params["model"] == name and params["size"] >= 128
    frames = {
        "free": read_image(base / (params["free"] + ".png")),
        "portrait": read_image(base / "portrait.png"),
        "clean": as_bytes(stimuli(params["size"])["clean_portrait"]),
    }
    directory = folder / "shifts"
    directory.mkdir(exist_ok=True, parents=True)
    model = load(name, device)
    scores = []
    original = {}
    for case, image in frames.items():
        labels = [("origin", 0, (0, 0))]
        for direction, (vertical, horizontal) in DIRECTIONS.items():
            for n in range(1, 17):
                labels.append((direction, n, (vertical * n, horizontal * n)))
        for start in range(0, len(labels), batch):
            items = labels[start : start + batch]
            x = torch.stack([image.roll(offset, (1, 2)) for _, _, offset in items])
            rgb = x.to(device, memory_format=torch.channels_last).float() / 255
            output = as_bytes(decode(model, encode(model, rgb))).cpu()
            for (direction, n, offset), y in zip(items, output, strict=True):
                aligned = y.roll(tuple(-v for v in offset), (1, 2))
                measured = errors(image, aligned)
                if n == 0:
                    original[case] = measured["core_mse"]
                scores.append(
                    dict(
                        model=name,
                        case=case,
                        offset=n,
                        direction=direction,
                        core_db=-10 * np.log10(measured["core_mse"]),
                        change_db=10 * np.log10(original[case] / measured["core_mse"]),
                        **measured,
                    )
                )
    assert np.isfinite([row["change_db"] for row in scores]).all()
    (directory / f"{name}.json").write_text(json.dumps(scores, indent=2, allow_nan=False))
    print(name, "scored", len(scores), "shifts", flush=True)


def report(folder: Path, names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    export = DEV_DIRECTORY / "ar09_vae" / "images" / "worst-case" / folder.name
    export.mkdir(exist_ok=True, parents=True)
    rows = []
    all_curves = []
    for name in names:
        data = json.loads((folder / "shifts" / f"{name}.json").read_text())
        rows.extend(data)
        frame = {}
        for case in CASES:
            frame[case] = np.array([r["change_db"] for r in data if r["case"] == case])[1:].reshape(
                3, 16
            )
        free = frame["free"].mean(axis=0)
        photo = (frame["portrait"] - frame["clean"]).mean(axis=0)
        all_curves.append([free, photo])
        print(
            name,
            "gain 1 4 7 8 9 15 16",
            *(v[[0, 3, 6, 7, 8, 14, 15]].round(3).tolist() for v in (free, photo)),
        )
    with (export / "shifts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    figure, panels = plt.subplots(
        2, 1, figsize=(17, max(7.5, len(names) * 0.84 + 3)), dpi=135, facecolor="#f5f8fb"
    )
    figure.subplots_adjust(top=0.836, left=0.101, bottom=0.11, right=0.966, hspace=0.32)
    figure.text(
        0.043,
        0.942,
        "Which pixel shifts preserve the failure?",
        fontsize=23,
        weight="bold",
        color="#132941",
    )
    figure.text(
        0.043,
        0.904,
        "Gain in central PSNR after translating the input and reversing the translation after decoding. A value near 0 dB means the error survives.",
        fontsize=13,
        color="#455b70",
    )
    titles = [
        "Unrestricted image",
        "Portrait with ±8 levels   /   corrected for the same shift of the clean image",
    ]
    for i, axis in enumerate(panels):
        matrix = np.array(all_curves)[:, i]
        scale = max(np.max(np.abs(matrix)), 1.0e-5)
        plot = axis.imshow(matrix, cmap="RdBu", aspect="auto", vmin=-scale, vmax=scale)
        for y, row in enumerate(matrix):
            for x, value in enumerate(row):
                axis.text(
                    x,
                    y,
                    f"{value:.2f}",
                    fontsize=10,
                    color="white" if abs(value) > scale * 0.57 else "#132941",
                    ha="center",
                    va="center",
                )
        for x in (7, 15):
            axis.add_patch(
                plt.Rectangle(
                    (x - 0.49, -0.48),
                    0.98,
                    len(names) - 0.04,
                    edgecolor="#132941",
                    linewidth=2,
                    facecolor="none",
                )
            )
        axis.set_yticks(range(len(names)), [LABELS.get(n, n) for n in names])
        axis.set_xticks(range(16), [f"{i} px" for i in range(1, 17)])
        axis.tick_params(length=0, pad=6, colors="#233a53", labelsize=11)
        axis.set_title(titles[i], loc="left", pad=10, fontsize=15, weight="bold", color="#132941")
        for spine in axis.spines.values():
            spine.set_visible(False)
        assert np.isfinite(plot.get_array()).all()
    figure.text(
        0.043,
        0.031,
        "Mean of horizontal, vertical and diagonal translations with wraparound. Only the central quarter of the area is scored. Blue means the error shrinks.",
        fontsize=12,
        color="#455b70",
    )
    figure.savefig(export / "shifts.png")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=MODELS)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--tag", default="rgb256")
    args = parser.parse_args()
    assert args.batch > 0 and args.tag.replace("_", "").isalnum()
    if args.plot:
        report(BASE / args.tag, args.models)
    else:
        for name in args.models:
            measure(BASE / args.tag, name, args.device, args.batch)


if __name__ == "__main__":
    main()
