"""Compare texture and grid responses on matched ordinary and regularized continuations."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from decoder_chart import count_steps
from late_contrast import difference
from late_detail import ROOT, channel_detail
from late_phase import BASE, FOLDER, write_json
from late_steps import CODES, PLOTS, SOURCE, overall, read

GROUPS = (
    (
        "weak_0_0",
        "weak_2_0",
        "weak_5_0",
        "weak_10_0",
        "weak_5_0_relative",
        "weak_10_0_relative",
        "weak_20_0_relative",
    ),
    ("weak_0_0_texture", "weak_10_0_texture", "weak_10_0_texture_relative"),
    ("raw_0_0", "raw_10_0", "raw_10_0_relative"),
)
ORIGINAL = json.loads(SOURCE.read_text())["cases"] if SOURCE.is_file() else {}
LABELS = {
    "weak_0_0": "Teacher 0.02     Gram 0.6",
    "weak_0_0_texture": "Teacher 0.02     Gram 2.4",
    "raw_0_0": "Teacher 0.10     Gram 0.6",
    "decoder_0_0": "Encoder frozen     Gram 0.6",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def influences(counts: np.ndarray) -> np.ndarray:
    """Get [N] linearized boundary minus midpoint excess in points for [N,8,4] step counts."""
    selected = counts[:, [0, 4], 0]
    events = counts[:, [0, 4], 1]
    totals = events.sum(0) / selected.sum(0)
    responses = 100 * (events - selected * totals) / selected.mean(0)
    return responses[:, 0] - responses[:, 1]


def measurements(groups: list[list[str]]) -> dict:
    """Collect per-trial metrics on identical images, draws and smooth regions for all comparisons."""
    reference = read(BASE)
    original = load(ROOT / f"{BASE}.json")
    masks = count_steps(reference, reference)[:, :, 0]
    signatures = set()
    rows = {}
    for group in groups:
        for index, tag in enumerate(group):
            trial = load(FOLDER / f"{tag}.json")
            end = trial["points"][-1]
            data = load(ROOT / f"{tag}.json")
            codes = load(CODES / f"{tag}.json")
            validation = load(FOLDER / "validation" / f"{tag}.json")
            assert (
                trial["checkpoint"]
                == data["digest"]
                == codes["checkpoint"]
                == validation["checkpoint"]
            )
            assert data["rows"] == original["rows"] and data["original"] == original["original"]
            assert codes["source"] == trial["denoiser"]
            assert (index == 0) == (trial["strength"] == 0)
            signatures.add(
                tuple(
                    trial[key]
                    for key in ("draws", "samples", "order", "noise", "weights", "denoiser")
                )
            )
            counts = count_steps(reference, read(tag))
            np.testing.assert_array_equal(masks, counts[:, :, 0])
            rates, pooled = overall(counts)
            if tag in ORIGINAL:
                np.testing.assert_allclose(rates, ORIGINAL[tag]["rates"], rtol=1e-10)
            excess = influences(counts)
            powers = {
                key: torch.tensor(data[key], dtype=torch.double)
                for key in ("restored", "generated")
            }
            correct = 100.0 * (np.asarray(end["predictions"]) == np.arange(10).repeat(96))
            assert abs(correct.mean() - 100 * end["accuracy"]) < 1e-5
            clean = np.asarray(end["per_image"])
            if index == 0:
                baseline = powers
                control = dict(pooled=pooled, excess=excess, class_correct=correct, clean=clean)
            record = dict(
                control=group[0],
                coefficient=trial["coefficient"],
                relative=trial.get("relative", False),
                clean=end["psnr"],
                response_db=end["response_psnr"],
                g10=end["profile"]["ratio"],
                class_accuracy=correct.mean(),
                drift=end["code_drift"],
                imagenette_db=data["psnr"],
                gratings=100 * float(np.asarray(end["gratings"]["0"])[:, 1].mean()),
                self_excess=100 * end["frozen_jumps"]["excess"],
                boundary=rates[0],
                midpoint=rates[4],
                excess=rates[0] - rates[4],
                pooled=rates[-1],
                phases=rates.tolist(),
                **{key: channel_detail(powers[key], baseline[key]) for key in powers},
                delta_class=difference(correct - control["class_correct"]),
                delta_clean=difference(clean - control["clean"]),
            )
            for field, effect in (("excess", excess), ("pooled", pooled)):
                delta = effect - control[field]
                assert abs(delta.mean()) < 1e-10
                record["delta_" + field] = [
                    record[field] - rows.get(group[0], record)[field],
                    difference(delta)[1],
                ]
            rows[tag] = record
            print(
                tag,
                *(
                    round(record[k], 4)
                    for k in ("clean", "class_accuracy", "g10", "excess", "pooled")
                ),
                *(round(record[k]["bands"][-1], 4) for k in powers),
                flush=True,
            )
    assert len(signatures) == 1
    return dict(control=BASE, groups=groups, trials=rows)


def plot(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["trials"]
    groups = result["groups"]
    ink, gray = "#172d3d", "#48626e"
    colors = ("#445970", "#b4562d", "#007b78")
    labels = [
        "Loss",
        "8 px excess\npoints",
        "All steps\n%",
        "Power on fixed\ncodes, %",
        "Power on real\nphotos, %",
        "Noise ratio\nG10",
        "Class probe\n%",
    ]
    centers = [0.02, 0.247, 0.382, 0.535, 0.684, 0.818, 0.94]
    keys = ("excess", "pooled", "generated", "restored", "g10", "class_accuracy")
    formats = (".2f", ".2f", ".1f", ".1f", ".3f", ".2f")

    def value(record: dict, name: str) -> float:
        if name in ("restored", "generated"):
            return 100 * record[name]["bands"][-1]
        return record[name]

    scale = {key: max(abs(value(r, key)) for r in rows.values()) or 1.0 for key in keys}
    height = len(rows) + len(groups) * 1.25 + 5.25
    fig = plt.figure(figsize=(13.2, height * 0.42), facecolor="white", dpi=163)
    ax = fig.add_axes((0.018, 0.012, 0.964, 0.976))
    ax.set_xlim(0, 1)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def label(
        x: float,
        y: float,
        s: str,
        size: float = 11.2,
        color: str = ink,
        weight: str = "normal",
        align: str = "left",
    ) -> None:
        ax.text(x, y, s, ha=align, va="center", fontsize=size, color=color, fontweight=weight)

    label(
        0.008,
        0.58,
        "Which treatments reduce 8-pixel steps while keeping fine detail?",
        17.6,
        ink,
        "bold",
    )
    label(
        0.008,
        1.43,
        "0131 after 1,024 extra updates   /   fixed codes from the original DiT   /   new encodes for real photos",
        11.4,
        gray,
    )
    for i, (center, column) in enumerate(zip(centers, labels, strict=True)):
        label(center, 2.65, column, 10.8, gray, "bold", "center" if i else "left")
    index = 3.72
    for group in groups:
        ax.axhspan(index - 0.44, index + 0.4, color="#eaf0f3")
        label(0.02, index, LABELS[group[0]], 11.2, ink, "bold")
        index += 1.02
        for tag in group:
            row = rows[tag]
            color = colors[0 if row["coefficient"] == 0 else 1 + int(row["relative"])]
            mode = "Relative" if row["relative"] else "Peaks"
            title = "Control" if row["coefficient"] == 0 else f"{mode}  {row['coefficient']:.2f}"
            label(0.02, index, title, 11.3, color, "bold")
            for x, key, format_code in zip(centers[1:], keys, formats, strict=True):
                score = value(row, key)
                if key in ("generated", "restored", "excess", "pooled"):
                    length = 0.11 * abs(score) / scale[key]
                    ax.fill_between(
                        [x - 0.055, x - 0.055 + length],
                        index - 0.36,
                        index + 0.32,
                        color=color,
                        alpha=0.16,
                        lw=0,
                    )
                label(x, index, format(score, format_code), 11.7, ink, "normal", "center")
            index += 1.0
        index += 0.23
    label(
        0.008,
        index + 0.13,
        "Power compares the 3/8–1/2 cycle per pixel band with the control in each group. Paired sets of 640 images per source.",
        10.2,
        gray,
    )
    label(
        0.008,
        index + 0.87,
        "Step rates use the original decoder’s smooth regions. G10 uses 10% latent noise. The class probe uses 960 held-out images.",
        10.2,
        gray,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subsets = parser.add_mutually_exclusive_group()
    subsets.add_argument("--original", action="store_true")
    subsets.add_argument("--frozen", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    groups = [[tag for tag in group if not args.original or tag in ORIGINAL] for group in GROUPS]
    name = "phase-choices-0131" + ("-original" if args.original else "")
    if args.frozen:
        groups.append(["decoder_0_0", "decoder_10_0", "decoder_10_0_relative"])
        name += "-frozen"
    target = FOLDER / f"{name}.json"
    if args.plot_only:
        result = load(target)
    else:
        result = measurements(groups)
        write_json(target, result)
    plot(result, PLOTS / f"{name}.png")


if __name__ == "__main__":
    main()
