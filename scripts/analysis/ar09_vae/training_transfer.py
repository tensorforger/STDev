"""Compare controlled changes separately for each AR09 architecture and initialization."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from results import records

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae"
DESTINATION = DEV_DIRECTORY / "ar09_vae" / "images"
METRICS = ("patch_fid", "fid", "psnr", "dit_fid_5min", "steps")
CONTRASTS = [
    ("Gram 0.3 to 0.6", "WiT 4.7M with critic", "0043", "0050"),
    ("Gram 0.3 to 0.6", "FLUX.2 local, seed 0", "0074", "0093"),
    ("Gram 0.3 to 0.6", "FLUX.2 local, seed 1", "0101", "0100"),
    ("Gram 0.3 to 0.6", "FLUX.2 with teacher", "0075", "0104"),
    ("Gram 0.6 to 2.4", "FLUX.2 local, seed 0", "0093", "0103"),
    ("Gram 0.6 to 2.4", "FLUX.2 local, seed 1", "0100", "0111"),
    ("Gram 0.6 to 2.4", "FLUX.2 with teacher", "0104", "0106"),
    ("Gram 0.6 to 2.4", "WiT 4.7M with critic", "0112", "0114"),
    ("Gram 0.6 to 2.4", "WiT 4.7M, no critic", "0113", "0115"),
    ("Drop critic", "FLUX.2 local, Gram 0.3", "0064", "0074"),
    ("Drop critic", "FLUX.2 teacher, Gram 0.3", "0063", "0075"),
    ("Drop critic", "WiT 4.7M, Gram 0.6", "0112", "0113"),
    ("Drop critic", "WiT 4.7M, Gram 2.4", "0114", "0115"),
    ("Add teacher", "FLUX.2 local, Gram 0.3", "0074", "0075"),
    ("Add teacher", "FLUX.2 local, Gram 0.6", "0093", "0104"),
    ("Add teacher", "FLUX.2 local, Gram 1.2", "0102", "0105"),
    ("Add teacher", "FLUX.2 local, Gram 2.4", "0103", "0106"),
    ("Add teacher", "WiT, FLUX.2 ×0.02", "0113", "0116"),
    ("Add teacher", "WiT, FLUX.2 ×0.10", "0113", "0117"),
    ("Add teacher", "WiT, KVAE ×0.02", "0113", "0118"),
    ("Add teacher", "WiT, KVAE ×0.10", "0113", "0119"),
]


def comparisons(lookup: dict[str, dict]) -> list[dict]:
    """Build within-family pairs at one seed and equal time, retaining both raw values."""
    rows = []
    for change, family, source, target in CONTRASTS:
        if source not in lookup or target not in lookup:
            continue
        a, b = lookup[source], lookup[target]
        for field in (
            "architecture",
            "parameters",
            "screened",
            "seed",
            "batch",
            "crop",
            "learning_rate",
            "kl_weight",
            "initialization",
        ):
            assert a[field] == b[field], (field, source, target)
        row = dict(
            change=change,
            family=family,
            source=source,
            target=target,
            seed=a["seed"],
            screened=a["screened"],
        )
        for metric in METRICS:
            row["start_" + metric] = a.get(metric)
            row["end_" + metric] = b.get(metric)
            row["delta_" + metric] = b[metric] - a[metric] if metric in a and metric in b else None
        rows.append(row)
    return rows


def display(rows: list[dict], ref: dict) -> None:
    """Summarize differences without treating time-matched results as equal-step experiments."""
    ink, muted = "#172D44", "#4A6073"
    height = 4.1 + 0.43 * len(rows)
    figure = plt.figure(figsize=(16.6, height), dpi=131, facecolor="#F4F7FA")
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set_xlim(0, 16.6)
    axis.set_ylim(height, 0)
    axis.set_axis_off()
    axis.text(0.53, 0.61, "Which training changes transfer?", fontsize=24, weight="bold", color=ink)
    axis.text(
        0.53,
        1.08,
        "30 minutes per VAE    /    Axis v1 1k at 1024²    /    5-minute DiT on Imagenette    /    Each row changes one training setting",
        fontsize=13,
        color=muted,
    )
    labels = [
        "Change",
        "Model",
        "Run pair",
        "Patch FID",
        "Δ patch",
        "Δ FID",
        "Δ dB",
        "Δ DiT",
        "Δ steps",
    ]
    positions = [0.54, 2.85, 6.14, 10.03, 11.31, 12.58, 13.61, 14.73, 16.08]
    for i, title in enumerate(labels):
        axis.text(
            positions[i],
            1.77,
            title,
            ha="right" if i >= 3 else "left",
            fontsize=11.6,
            color=ink,
            weight="bold",
        )
    last = ""
    for i, row in enumerate(rows):
        y = 2.22 + i * 0.43
        if row["change"] != last:
            axis.hlines(y - 0.30, 0.48, 16.15, color="#A8BBCA", linewidth=1)
        if i % 2 == 0:
            axis.axhspan(y - 0.28, y + 0.12, xmin=0.029, xmax=0.972, color="white", zorder=-1)
        labels = [
            row["change"] if row["change"] != last else "",
            row["family"] + (" *" if not row["screened"] else ""),
            f"{row['source']} → {row['target']}",
            f"{row['start_patch_fid']:.3f} → {row['end_patch_fid']:.3f}",
        ]
        for j, word in enumerate(labels):
            axis.text(
                positions[j],
                y,
                word,
                ha="right" if j >= 3 else "left",
                fontsize=11.5,
                color=ink,
                weight="bold" if j == 0 else "normal",
            )
        for j, metric in enumerate(METRICS):
            delta = row["delta_" + metric]
            color = muted
            if delta is not None and metric != "steps":
                better = delta > 0 if metric == "psnr" else delta < 0
                color = "#006B59" if better else "#A6442A"
            digits = (4, 4, 2, 2, 0)[j]
            value = "—" if delta is None else f"{delta:+,.{digits}f}"
            axis.text(
                positions[j + 4],
                y,
                value,
                ha="right",
                fontsize=11.3,
                color=color,
                weight="bold" if not j else "normal",
            )
        last = row["change"]
    axis.text(
        0.54,
        height - 1.21,
        f"FLUX.2 full reference    Patch FID {ref['patch_fid']:.3f}    /    FID {ref['fid']:.3f}    /    PSNR {ref['psnr']:.2f} dB    /    DiT FID {ref['dit_fid_5min']:.2f}",
        color=ink,
        fontsize=12,
        weight="bold",
    )
    axis.text(
        0.54,
        height - 0.77,
        "Deltas are second minus first. Green indicates a better point estimate. Each pair uses one VAE seed and includes changes in throughput.",
        color=muted,
        fontsize=11,
    )
    axis.text(
        0.54,
        height - 0.40,
        "* Original training sampler. Other pairs exclude seven training images. Teacher losses match raw latent means. DiT uses EMA and 24 Euler steps without guidance.",
        color=muted,
        fontsize=11,
    )
    destination = DESTINATION / "recipe-transfer.png"
    destination.parent.mkdir(exist_ok=True, parents=True)
    figure.savefig(destination)
    plt.close(figure)
    print(destination)


def main() -> None:
    lookup = {r["name"]: r for r in records(30)}
    rows = comparisons(lookup)
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "recipe_transfer_30min.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    display(rows, lookup["flux2"])


if __name__ == "__main__":
    main()
