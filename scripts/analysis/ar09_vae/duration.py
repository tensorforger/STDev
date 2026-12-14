"""Audit matched 30- and 120-minute VAE pairs and show changes in both tasks."""

import argparse
import ast
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stdev.paths import RESEARCH_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY, research_run_directory

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "learnability"))
sys.path.insert(0, str(Path(__file__).parent))
from common import write_json
from generation import IMAGE, INK, MUTED, PAPER, ROOT, records
from paired_axis import stats

PAIRS = (
    ("0124", "0128", "Local FLUX.2   /   Gram 4.8"),
    ("0106", "0129", "Local FLUX.2 + teacher   /   Gram 2.4"),
    ("0123", "0130", "Wide WiT   /   Gram 0.6"),
    ("0127", "0131", "Wide WiT + KVAE   /   Gram 0.6"),
)


def verify_source(short: str, long: str) -> None:
    """Check that the training logic only adds intermediate saves and changes the time budget."""
    base = RESEARCH_DIRECTORY / "ar09_vae" / "runs"
    old = (base / f"run_{short}.py").read_text()
    new = (base / f"run_{long}.py").read_text()
    changes = (
        ("SECONDS = 7200", "SECONDS = 1800"),
        ("        next_snapshot = 1800\n        snapshots = []\n", ""),
        ("            snapshots=snapshots,\n", ""),
    )
    for before, after in changes:
        assert new.count(before) == 1
        new = new.replace(before, after)
    begin = new.index(
        "            if not smoke and elapsed >= next_snapshot and next_snapshot < SECONDS:"
    )
    end = new.index("            if elapsed >= next_report or elapsed >= SECONDS or smoke:", begin)
    assert (
        "torch.save(model.state_dict(), path)" in new[begin:end]
        and "elapsed = completed" in new[begin:end]
    )
    assert ast.dump(ast.parse(old)) == ast.dump(ast.parse(new[:begin] + new[end:]))


def controls(name: str) -> dict:
    point = json.loads(
        (
            RESEARCH_OUTPUTS_DIRECTORY
            / "ar09_vae"
            / "learnability"
            / "quick"
            / name
            / "metrics.json"
        ).read_text()
    )
    assert point["steps"] == 15136 and not point["smoke"]
    return {
        key: point[key]
        for key in [
            "draw",
            "initial_sha256",
            "seed",
            "batch",
            "ema",
            "euler_steps",
            "sampling_seed",
            "shift",
            "hff",
            "steps",
        ]
    }


def measure() -> tuple[list[dict], dict]:
    short = {row["name"]: row for row in records(30)}
    long = {row["name"]: row for row in records(120)}
    output = []
    baseline = controls(PAIRS[0][0])
    for old, new, label in PAIRS:
        assert controls(old) == controls(new) == baseline
        before, after = short[old], long[new]
        for key in (
            "initialization",
            "architecture",
            "parameters",
            "batch",
            "crop",
            "kl_weight",
            "seed",
            "learning_rate",
            "screened",
            "sampler",
            "hff",
        ):
            assert before[key] == after[key]
        train = json.loads(
            (research_run_directory("ar09_vae", "run_" + new) / "train.json").read_text()
        )
        assert [row["minute"] for row in train["snapshots"]] == [30, 60, 90]
        quality = stats(new, old)[0]
        change = {
            key: after[key] - before[key]
            for key in (
                "patch_fid",
                "fid",
                "psnr",
                "ciede2000",
                "dit_fid_5min",
                "dit_accuracy_5min",
            )
        }
        assert abs(quality["psnr"]["change"] - change["psnr"]) < 1e-5
        row = dict(
            before=before,
            after=after,
            label=label,
            deltas=change,
            axis=quality,
            updates=after["steps"] / before["steps"],
        )
        output.append(row)
        print(
            old,
            new,
            *(round(change[key], 5) for key in change),
            "updates x",
            round(row["updates"], 3),
            "PSNR wins",
            quality["psnr"]["better"],
        )
    return output, short["flux2"]


def chart(rows: list[dict], reference: dict) -> None:
    figure = plt.figure(figsize=(16.6, 8.7), dpi=140, facecolor=PAPER)
    figure.text(
        0.048,
        0.915,
        "What changes when the VAE trains for two hours?",
        color=INK,
        fontsize=23,
        weight="bold",
    )
    figure.text(
        0.048,
        0.854,
        "Same initialization and training recipe within each pair   /   Separate runs from step zero   /   Dots mark the result at each budget",
        color=MUTED,
        fontsize=12.4,
    )
    colors = ("#6C8299", "#006C67")
    labels = ("30 min", "120 min")
    for x, label, color in zip((0.05, 0.149), labels, colors, strict=True):
        figure.text(x, 0.767, "●   " + label, fontsize=12.4, color=color, weight="bold")
    for index, row in enumerate(rows):
        y = 0.678 - index * 0.135
        figure.text(
            0.05, y + 0.009, row["label"], fontsize=11.4, color=INK, weight="bold", va="center"
        )
        figure.text(
            0.05,
            y - 0.027,
            f"{row['before']['name']}  →  {row['after']['name']}     /     {row['updates']:.2f}× updates",
            fontsize=10.4,
            color=MUTED,
            va="center",
        )
    for column, (key, title, format_) in enumerate(
        [
            ("patch_fid", "Axis patch_fid ↓", ".4f"),
            ("psnr", "Axis PSNR in dB ↑", ".2f"),
            ("dit_fid_5min", "DiT generation FID ↓", ".1f"),
        ]
    ):
        panel = figure.add_axes((0.325 + 0.224 * column, 0.205, 0.192, 0.54))
        panel.set_title(title, fontsize=14.2, loc="left", color=INK, weight="bold", pad=13)
        panel.set_ylim(-0.5, len(rows) - 0.5)
        panel.set_yticks([])
        panel.grid(axis="x", color="#E0E7ED")
        panel.tick_params(axis="x", length=0, labelsize=10.4, pad=7, colors=MUTED)
        for spine in panel.spines.values():
            spine.set_color("#DCE4EB")
        panel.axvline(reference[key], ls="--", color="#B95D40", alpha=0.86, lw=1.6)
        for index, row in enumerate(rows):
            y = len(rows) - index - 1
            if index:
                panel.axhline(y + 0.5, color="#E0E7ED")
            numbers = [row["before"][key], row["after"][key]]
            panel.plot(numbers, [y, y], color="#9EB4C8", lw=2.3, zorder=3)
            for i, (value, color) in enumerate(zip(numbers, colors, strict=True)):
                panel.scatter(
                    value,
                    y,
                    s=88,
                    c=color,
                    marker="oD"[i],
                    linewidths=0.9,
                    edgecolor="white",
                    zorder=4,
                )
                panel.text(
                    value,
                    y + (0.21 if not i else -0.21),
                    format(value, format_),
                    color=color,
                    fontsize=10.7,
                    weight="bold",
                    va="center",
                    ha="center",
                )
        panel.margins(x=0.20)
    figure.text(
        0.048,
        0.100,
        "Dashed lines mark FLUX.2 full. Axis v1 uses all 1,000 photographs at 1024², raw VAE weights and posterior means. Each pair uses one seed.",
        color=INK,
        fontsize=11.5,
    )
    figure.text(
        0.048,
        0.054,
        "Every DiT uses the same 15,136 updates and sampling draws on Imagenette 128². FID uses 3,925 generations with 24 uniform Euler steps and EMA weights.",
        color=MUTED,
        fontsize=11.2,
    )
    destination = IMAGE / "curves" / "duration-round33.png"
    destination.parent.mkdir(exist_ok=True, parents=True)
    figure.savefig(destination)
    plt.close(figure)
    print(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for old, new, _ in PAIRS:
        verify_source(old, new)
        print(old, new, "matched")
    if not args.verify_only:
        rows, reference = measure()
        chart(rows, reference)
        write_json(ROOT / "duration_round33.json", dict(pairs=rows, reference=reference))


if __name__ == "__main__":
    main()
