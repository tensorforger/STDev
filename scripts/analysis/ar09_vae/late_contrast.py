"""Compare matched continuations with uncertainty on the corresponding photo sets."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from late_evaluation import FOLDER, IMAGES, OUTPUT, digest, estimates, paired_kernel, write_json
from steppe import IMAGES as FIGURES

TRIALS = ("raw_0_0", "weak_0_0", "raw_10_0", "weak_10_0", "weak_0_0_texture", "weak_10_0_texture")
LABELS = ("0.10", "0.02", "0.10 + peaks", "0.02 + peaks", "0.02 + texture", "0.02 + both")
PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (1, 4), (3, 5), (0, 5))


def read(tag: str) -> dict:
    return json.loads((FOLDER / f"{tag}.json").read_text())


def difference(values: np.ndarray) -> list[float]:
    return [float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))]


def data(rows: dict) -> dict:
    """Collect per-photo measurements and jackknife values for six continuations."""
    photos = OUTPUT / "original.npy"
    assert digest(photos) == json.loads(photos.with_suffix(".json").read_text())["features"]
    original = torch.from_numpy(np.load(photos))
    signatures = set()
    effects = {}
    truth = np.arange(10).repeat(96)
    for tag in TRIALS:
        record = read(tag)
        signatures.add(
            tuple(record[k] for k in ("draws", "samples", "order", "noise", "weights", "denoiser"))
        )
        end = record["points"][-1]
        correct = 100.0 * (np.asarray(end["predictions"]) == truth)
        assert abs(correct.mean() - 100 * end["accuracy"]) < 1e-5
        path = OUTPUT / f"{tag}.npy"
        saved = json.loads(path.with_suffix(".json").read_text())
        assert digest(path) == saved["features"] and saved["sha256"] == record["checkpoint"]
        kid = 1e6 * estimates(paired_kernel(original, torch.from_numpy(np.load(path)))).numpy()
        assert abs(kid[0] - rows[tag]["kid_micro"]) < 1e-5
        power = np.asarray(rows[tag]["ratios"])[3]
        effects[tag] = dict(
            probe=correct,
            small=np.asarray(end["per_image"]),
            native=np.asarray(saved["psnr"]),
            kid=kid,
            high=power,
            grid=np.asarray(end["profile"]["per_image_energy"]),
        )
    assert len(signatures) == 1
    return effects


def contrasts(rows: dict) -> dict:
    by_tag = data(rows)
    results = {}
    for i, j in PAIRS:
        a, b = [by_tag[TRIALS[k]] for k in (i, j)]
        measures = {k: difference(b[k] - a[k]) for k in ("probe", "small", "native")}
        sensitivity = b["kid"] - a["kid"]
        measures["kid_micro"] = [
            float(sensitivity[0]),
            float(sensitivity[1:].std() * np.sqrt(IMAGES - 1)),
        ]
        rng = np.random.default_rng(20261212)
        sampled = rng.integers(0, len(a["grid"]), (10000, len(a["grid"])))

        def ratio(power: np.ndarray) -> np.ndarray:
            mean = np.vstack([power.mean(0), power[sampled].mean(1)])
            return np.sqrt(mean[:, 0] / mean[:, 1:].mean(1))

        difference_grid = ratio(b["grid"]) - ratio(a["grid"])
        measures["boundary"] = [
            float(difference_grid[0]),
            *np.quantile(difference_grid[1:], [0.025, 0.975]).tolist(),
        ]
        measures["subset_patch_fid"] = float(
            rows[TRIALS[j]]["subset_patch_fid"] - rows[TRIALS[i]]["subset_patch_fid"]
        )
        measures["power_delta"] = (b["high"] - a["high"]).tolist()
        results[f"{TRIALS[j]} minus {TRIALS[i]}"] = measures
        print(
            i,
            j,
            *[
                f"{a:.4f}±{b:.4f}"
                for a, b in [measures[k] for k in ("probe", "small", "native", "kid_micro")]
            ],
            "ΔG",
            np.round(measures["boundary"], 4),
        )
    return results


def overview(rows: dict) -> list[dict]:
    summaries = []
    for tag, label in zip(TRIALS, LABELS, strict=True):
        trial = read(tag)
        final = trial["points"][-1]
        row = rows[tag]
        summary = dict(
            tag=tag,
            label=label,
            dB=row["psnr"],
            fid=row["subset_patch_fid"],
            kid=row["kid_micro"],
            accuracy=100 * final["accuracy"],
            phase=final["profile"]["ratio"],
            excess=100 * final["frozen_jumps"]["excess"],
            gain=100 * float(np.asarray(final["gratings"]["0"])[:, 1].mean()),
            drift=final["code_drift"],
            power=row["ratios"][3][0],
            transfer=row["ratios"][3][1],
            other=row["ratios"][3][3],
            correlation=row["ratios"][3][4],
        )
        summaries.append(summary)
        print(tag, *[round(x, 4) for x in list(summary.values())[2:]])
    return summaries


def plot(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.9), sharex=True)
    fig.subplots_adjust(left=0.095, right=0.97, top=0.785, bottom=0.19, hspace=0.41, wspace=0.265)
    fig.text(
        0.028,
        0.924,
        "What changes in the last 1,024 updates?",
        fontsize=19,
        weight="bold",
        color="#112839",
    )
    fig.text(
        0.028,
        0.871,
        "Six continuations of scratch WiT 0131    /    Same images and draws    /    Labels give final KVAE weight and added losses",
        fontsize=11,
        color="#495e6c",
    )
    colors = ["#597b9f", "#597b9f", "#177765", "#177765", "#ad7025", "#ad7025"]
    rng = range(len(rows))
    settings = [
        ("dB", "Axis PSNR (dB)", ".2f"),
        ("fid", "Axis subset patch FID", ".3f"),
        ("accuracy", "Class accuracy (%)", ".1f"),
        ("phase", "10% noise gradient ratio", ".3f"),
        ("excess", "Color step excess (pp)", ".2f"),
        ("gain", "8 px contrast retained (%)", ".1f"),
    ]
    for ax, (key, title, formatting) in zip(axes.flat, settings, strict=True):
        values = np.asarray([r[key] for r in rows])
        if key == "phase":
            ax.axhline(1.0, ls="--", color="#bd4f30", lw=1)
        low = min(float(values.min()), 1.0) if key == "phase" else float(values.min())
        span = max(values.max() - low, 0.01)
        ax.scatter(list(rng), values, c=colors, s=55, zorder=3)
        for i, v in enumerate(values):
            txt = format(v, formatting)
            ax.annotate(
                txt, (i, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9
            )
        ax.set_ylim(low - 0.16 * span, low + 1.35 * span)
        ax.set_xlim(-0.48, 5.48)
        ax.set_xticks(list(rng), LABELS, rotation=35, ha="right", fontsize=9)
        ax.set_title(title, loc="left", weight="bold", pad=12, fontsize=11)
        ax.grid(axis="y", c="#d7e2e9")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    fig.text(
        0.028,
        0.05,
        "Axis uses 128 photos and 2,048 patches, separate from the 1k leaderboard. Noise uses 192 crops. Color steps use 640 fixed codes from the original DiT.",
        fontsize=10,
        color="#495e6c",
    )
    path = FIGURES.parent / "late-phase-0131.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    output = OUTPUT / "paired.json"
    if args.plot_only:
        summary = json.loads(output.read_text())["models"]
    else:
        source = OUTPUT / ("comparison-0131-" + "-".join(TRIALS) + ".json")
        rows = {item["name"]: item for item in json.loads(source.read_text())["rows"]}
        summary = overview(rows)
        write_json(output, dict(models=summary, effects=contrasts(rows)))
    plot(summary)


if __name__ == "__main__":
    main()
