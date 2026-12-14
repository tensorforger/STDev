"""Compare the original and channel-invariant class probes against the short generation test."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from channel_probe import OUTPUT
from generation import IMAGE, INK, MUTED, PAPER, group
from results import records

LABELS = {
    "flux2": "FLUX.2 full",
    "kvae": "KVAE 3.0",
    "0103": "Local FLUX.2",
    "0106": "Local FLUX.2 + teacher",
    "0089": "Local KVAE + teacher",
    "0113": "WiT",
    "0117": "WiT + FLUX.2",
    "0119": "WiT + KVAE",
}


def measurements(minutes: int) -> list[dict]:
    selected = []
    for row in records(minutes):
        name = row["name"]
        source = OUTPUT / f"{name}.json"
        if not source.exists() or "dit_fid_5min" not in row:
            continue
        data = json.loads(source.read_text())
        assert row["imagenette_ridge"] == data["native"]
        selected.append(
            dict(
                name=name,
                series=group(row),
                generation=row["dit_fid_5min"],
                edge=row["edge_energy"],
                native=data["native"],
                full=data["full"],
                error=data.get("invariance_error"),
                leading=[data["subspaces"][f"highest_{k}"]["full"] for k in (4, 8, 16, 24, 32)],
                trailing=data["subspaces"]["lowest_16"]["full"],
            )
        )
    return selected


def chart(rows: list[dict], names: list[str], path: Path) -> None:
    lookup = {r["name"]: r for r in rows}
    displayed = sorted((lookup[name] for name in names), key=lambda r: -r["full"])
    colors = ["#D15E39", "#007F72"]
    figure = plt.figure(figsize=(16.6, 9.3), dpi=140, facecolor=PAPER)
    figure.text(
        0.045,
        0.915,
        "How much class information is visible in the latent channels?",
        weight="bold",
        fontsize=22,
        color=INK,
    )
    figure.text(
        0.045,
        0.856,
        "Frozen VAE    /    Imagenette 128²    /    Ridge probe trained on 9,469 images    /    3,925 validation images    /    10 classes",
        color=MUTED,
        fontsize=12,
    )
    panel = figure.add_axes((0.245, 0.184, 0.402, 0.567))
    panel.set_title(
        "Validation accuracy   (%)", loc="left", weight="bold", fontsize=14, color=INK, pad=14
    )
    panel.set_facecolor("white")
    panel.grid(axis="x", color="#E0E7ED")
    panel.set_axisbelow(True)
    y = np.arange(len(displayed))
    panel.set_yticks(
        y,
        [
            f"{LABELS.get(row['name'], row['name'])}"
            + (f"    {row['name']}" if row["name"].isdigit() and row["name"] in LABELS else "")
            for row in displayed
        ],
    )
    panel.set_ylim(len(y) - 0.44, -0.56)
    panel.tick_params(length=0, pad=10, labelsize=11, colors=INK)
    panel.set_xlim(30, 100)
    for line in panel.spines.values():
        line.set_color("#DCE4EB")
    for j, row in enumerate(displayed):
        values = np.array([row[k] for k in ["native", "full"]]) * 100
        panel.plot(values, [j, j], lw=3, color="#B6CED8")
        for i, value in enumerate(values):
            panel.scatter(
                value,
                j,
                s=90,
                facecolor=colors[i],
                marker=["o", "D"][i],
                edgecolor="white",
                linewidth=1,
                zorder=3,
            )
            panel.text(
                value + (-1.28 if i == 0 else 1.28),
                j,
                f"{value:.1f}",
                va="center",
                ha="right" if i == 0 else "left",
                fontsize=10.4,
                color=colors[i],
                weight="bold",
            )
    for left, label, color in [
        (0.245, "●   Means and standard deviations", colors[0]),
        (0.472, "◆   Means and full covariance", colors[1]),
    ]:
        figure.text(left, 0.795, label, color=color, weight="bold", fontsize=11.2)
    extra = figure.add_axes((0.676, 0.184, 0.277, 0.567))
    extra.set_xlim(0, 1)
    extra.set_ylim(panel.get_ylim())
    extra.axis("off")
    for x, label in [(0.19, "First 16"), (0.57, "Last 16"), (0.979, "DiT FID")]:
        extra.text(
            x,
            1.04,
            label,
            ha="right",
            weight="bold",
            color=INK,
            fontsize=12,
            transform=extra.transAxes,
        )
    for j, row in enumerate(displayed):
        for x, label in [
            (0.19, f"{row['leading'][2] * 100:.1f}%"),
            (0.57, f"{row['trailing'] * 100:.1f}%"),
            (0.979, f"{row['generation']:.2f}"),
        ]:
            extra.text(x, j, label, ha="right", va="center", color=INK, fontsize=11.6)
        extra.axhline(j + 0.48, color="#D6E1EB", lw=0.8)
    figure.text(
        0.045,
        0.081,
        "First and last 16 use separate covariance probes on directions ranked by the fraction of variance explained by differences in image means.",
        color=MUTED,
        fontsize=11,
    )
    figure.text(
        0.045,
        0.044,
        "The last column reports generation FID from a separate 21.9M DiT after 15,136 updates. Lower FID is better. The class probe does not train a generator.",
        color=MUTED,
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    print(path)


def summarize(rows: list[dict]) -> None:
    numeric = [r for r in rows if r["name"].isdigit()]
    groups = {
        "all": numeric,
        "early": [r for r in numeric if int(r["name"]) <= 75],
        "later": [r for r in numeric if int(r["name"]) > 75],
    }
    groups.update(
        {
            style: [r for r in numeric if r["series"] == style]
            for style in sorted({r["series"] for r in numeric})
        }
    )
    print("Group / count / Spearman for native, full, edge with 5-minute generation FID")
    for key, selected in groups.items():
        if len(selected) < 4:
            continue
        print(
            key,
            len(selected),
            *[
                round(
                    spearmanr(
                        [r["generation"] for r in selected], [r[q] for r in selected]
                    ).statistic,
                    4,
                )
                for q in ("native", "full", "edge")
            ],
        )
    print("Maximum score change", max((r["error"] or 0.0) for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=list(LABELS))
    parser.add_argument("--minutes", default=30, type=int)
    args = parser.parse_args()
    rows = measurements(args.minutes)
    summarize(rows)
    chart(rows, args.models, IMAGE / f"channel-probe-{args.minutes}min.png")


if __name__ == "__main__":
    main()
