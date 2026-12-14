"""Audit whether class readout under noise tracks DiT FID across and within AR09 families."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, VALIDATION, labels, write_json
from generation import IMAGE, INK, MUTED, PAPER, STYLES, group
from noised_probe import LEVELS, NOISE_SEEDS, OUTPUT
from predictors import TARGET, rank_correlation, scores
from results import ANALYSIS, records

FAMILIES = ("Local FLUX.2", "Local KVAE", "From scratch")
READOUTS = ("imagenette_ridge", "t0", "t0.25", "t0.5", "t0.75", "t0.9", "edge_energy", "patch_fid")
TRUTH = labels(VALIDATION).numpy()


def extract(name: str) -> dict:
    raw = json.loads((OUTPUT / f"{name}.json").read_text())
    assert (
        raw["name"] == name
        and tuple(raw["levels"]) == LEVELS
        and tuple(map(int, raw["draws"])) == NOISE_SEEDS
    )
    controls = json.loads((OUTPUT / "flux2.json").read_text())
    points = []
    for seed, draw in raw["draws"].items():
        baseline = controls["draws"][seed]
        assert draw["noise"] == baseline["noise"]
        assert draw["results"]["native"][-1] == baseline["results"]["native"][-1]
        rows = draw["results"]["native"]
        assert [p["t"] for p in rows] == list(LEVELS)
        correct = np.array([p["predictions"] for p in rows]) == TRUTH
        np.testing.assert_allclose(correct.mean(1), [p["accuracy"] for p in rows])
        points.append(correct)
    values = np.stack(points)
    assert np.all(values[:, 0] == values[:1, 0])
    return {
        f"t{level:g}": float(matrix.mean())
        for level, matrix in zip(LEVELS, values.transpose(1, 0, 2), strict=True)
    }


def cohort() -> list[dict]:
    chosen = []
    draws = set()
    for minutes in (30, 120):
        for row in records(minutes):
            name = row["name"]
            if not name.isdigit() or not row["screened"] or not 56 <= int(name) <= 135:
                continue
            assert row["group"] == "no DCT"
            source = json.loads((RESULTS / "quick" / name / "metrics.json").read_text())
            assert source["steps"] == 15136 and source["samples"] == 3925
            draws.add(source["draw"])
            chosen.append(
                dict(
                    name=name,
                    family=group(row),
                    minutes=minutes,
                    **{
                        key: row[key]
                        for key in (TARGET, "patch_fid", "imagenette_ridge", "edge_energy")
                    },
                    **extract(name),
                )
            )
    assert len(draws) == 1 and len(chosen) == 80
    return chosen


def evaluate(rows: list[dict]) -> dict:
    output = {}
    y = scores(rows, TARGET)
    i, j = np.triu_indices(len(y), 1)
    margin = np.abs(y[i] - y[j]) >= 5
    for key in READOUTS:
        x = scores(rows, key)
        assert np.isfinite(x).all()
        sign = 1 if key == "patch_fid" else -1
        direction = (x[i] - x[j]) * (y[i] - y[j]) * sign
        output[key] = dict(
            rho=rank_correlation(x, y),
            agreement=int(np.sum(direction[margin] > 0)),
            ties=int(np.sum(direction[margin] == 0)),
            pairs=int(margin.sum()),
        )
    return dict(n=len(y), readouts=output)


def draw(rows: list[dict], stats: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.7), dpi=155, facecolor=PAPER)
    fig.subplots_adjust(left=0.063, right=0.981, top=0.712, bottom=0.233, wspace=0.22)
    fig.text(
        0.055,
        0.907,
        "Can a class probe replace a short generation test?",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.055,
        0.843,
        "30-minute VAEs    /    5-minute DiT, Imagenette 128²    /    3,925 generations per VAE    /    lower FID is better",
        fontsize=11,
        color=MUTED,
    )
    for axis, family in zip(axes, FAMILIES, strict=True):
        group_rows = [r for r in rows if r["minutes"] == 30 and r["family"] == family]
        score = stats[family]["readouts"]
        y = scores(group_rows, TARGET)
        color = STYLES[family][0]
        axis.set_axisbelow(True)
        axis.grid(color="#e0e8ef")
        axis.tick_params(colors=MUTED, labelsize=9, length=0, pad=6)
        for side in axis.spines.values():
            side.set_color("#e0e8ef")
        axis.set_title(
            f"{family}   ·   {len(y)} models",
            loc="left",
            fontsize=12,
            weight="bold",
            pad=12,
            color=INK,
        )
        axis.scatter(
            100 * scores(group_rows, "t0.75"),
            y,
            s=52,
            c=color,
            edgecolor="white",
            linewidth=0.75,
            zorder=3,
        )
        axis.set_xlabel("Correct class at t = 0.75 (%)", labelpad=9, color=INK, fontsize=10)
        axis.margins(x=0.12, y=0.15)
        axis.text(
            0.025,
            -0.31,
            f"Spearman     clean {score['t0']['rho']:+.2f}     noisy {score['t0.75']['rho']:+.2f}",
            fontsize=10,
            color=color,
            weight="bold",
            transform=axis.transAxes,
        )
    axes[0].set_ylabel("Generation FID", color=INK, labelpad=9, fontsize=11)
    fig.text(
        0.055,
        0.035,
        "Class probe uses training-only covariance and mean features. Each panel has its own axes. These variants share data and recipes.",
        color=MUTED,
        fontsize=9.6,
    )
    fig.savefig(IMAGE / "noised-generation.png")
    plt.close(fig)


def main() -> None:
    rows = cohort()
    short = [r for r in rows if r["minutes"] == 30]
    groups = {"30 min": short, "120 min": [r for r in rows if r["minutes"] == 120]}
    groups.update({family: [r for r in short if r["family"] == family] for family in FAMILIES})
    groups["Main families"] = [r for r in short if r["family"] in FAMILIES]
    assert len(groups["Main families"]) == 70
    stats = {key: evaluate(group_rows) for key, group_rows in groups.items()}
    draw(rows, stats)
    write_json(ANALYSIS / "noised_generation.json", dict(stats=stats, rows=rows))
    print("Ranking", *READOUTS)
    for group_name, score in stats.items():
        print(
            group_name,
            score["n"],
            " ".join(f"{r['rho']:+.3f}" for r in score["readouts"].values()),
            "pairs",
            score["readouts"]["t0"]["pairs"],
            *[r["agreement"] for r in score["readouts"].values()],
        )


if __name__ == "__main__":
    main()
