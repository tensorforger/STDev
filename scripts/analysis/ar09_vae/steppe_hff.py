"""Separate changes in the patch distribution by ground-truth HFF quintile for matched Steppe runs."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(Path(__file__).parent))
from frequency import ratios
from late_evaluation import estimates, paired_kernel
from patch_effect import DESTINATION, distance, moments, steps_root
from protocol import write_json
from steppe import ANALYSIS, SOURCE, read
from steppe_steps import estimate

ROOT = ANALYSIS / "steppe_hff"


def evaluate(name: str, smoke: bool) -> None:
    dataset = steps_root(name, 120)
    source = torch.from_numpy(np.load(DESTINATION / "original.npy", mmap_mode="c"))
    predicted = torch.from_numpy(np.load(dataset / "patch_features.npy", mmap_mode="c"))
    assert source.shape == predicted.shape == (1000, 16, 2048)
    full = distance(moments(source), moments(predicted))
    measured = read(dataset / "metrics.json")
    assert abs(full - measured["quality"]["patch_fid"]) < 1e-5
    info = read(dataset / "per_image.json")
    assert info["sample_names"] == [f"{i:04d}" for i in range(1000)]
    hff = torch.load(SOURCE.parent / "hff.pt", weights_only=True, map_location="cpu").numpy()
    assert hff.shape == (1000,)
    order = np.argsort(hff, kind="stable")
    counts = torch.tensor(info["color_steps"], dtype=torch.double)
    spectra = np.load(dataset / "frequency.npy")
    groups = []
    for group in np.array_split(order, 5):
        original, generated = source[group], predicted[group]
        fid = distance(moments(original), moments(generated))
        kernel = paired_kernel(original, generated)
        values = estimates(kernel) * 1e6
        if smoke:
            torch.testing.assert_close(
                estimates(paired_kernel(original, original)),
                torch.zeros_like(values),
                atol=1e-10,
                rtol=0,
            )
            torch.testing.assert_close(
                values[1], estimates(kernel[1:, 1:])[0] * 1e6, atol=1e-9, rtol=1e-7
            )
        stats = ratios(spectra[group].sum(0))[3]
        mask = estimate(counts[group, 2])[0]
        record = dict(
            rows=group.tolist(),
            patch_fid=fid,
            kid=values.tolist(),
            psnr=float(np.asarray(info["psnr"])[group].mean()),
            excess=mask["excess"],
            power=stats[0],
            correlation=stats[4],
        )
        groups.append(record)
        print(
            name,
            len(groups),
            np.round(
                [fid, values[0].item(), record["psnr"], record["excess"], stats[0], stats[4]], 5
            ),
            flush=True,
        )
        if smoke:
            return
    write_json(
        ROOT / f"{name}.json",
        dict(controls=measured["settings"]["controls"], name=name, score=full, groups=groups),
    )


def report(names: list[str]) -> None:
    assert names[0] == "flux2"
    cases = [read(ROOT / f"{name}.json") for name in names]
    rows = []
    for i, base in enumerate(cases[0]["groups"]):
        for case in cases:
            row = case["groups"][i]
            assert case["controls"] == cases[0]["controls"] and row["rows"] == base["rows"]
            difference = np.subtract(row["kid"], base["kid"])
            values = dict(
                group=i + 1,
                name=case["name"],
                subset_patch_fid=row["patch_fid"],
                kid_micro=row["kid"][0],
                kid_delta=difference[0],
                kid_se=difference[1:].std() * np.sqrt(len(difference) - 2),
                psnr=row["psnr"],
                excess=row["excess"],
                power=row["power"],
                correlation=row["correlation"],
            )
            print(i + 1, case["name"], *np.round(list(values.values())[2:], 4))
            rows.append(values)
    write_json(ROOT / "comparison.json", rows)


def plot() -> None:
    """Compare the same four representations on reconstruction, generation and upscaling."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from steppe import IMAGES

    def rows(path: Path) -> list[dict]:
        with path.open() as stream:
            return list(csv.DictReader(stream))

    recon = {r["name"]: r for r in rows(ANALYSIS / "results_120min.csv")}
    up = {r["vae"]: r for r in rows(ANALYSIS / "steppe-axis-1k-120min.csv")}
    hff = read(ROOT / "comparison.json")
    edges = rows(ANALYSIS / "steppe_response" / "comparison.csv")
    order = ("flux2", "0132", "0133", "0130")
    labels = ("FLUX.2 full", "0132  ·  local FLUX.2", "0133  ·  local KVAE", "0130  ·  scratch WiT")
    colors = ("#42607c", "#008775", "#c26120", "#8656b9")
    ink, muted, rule = "#132f49", "#526c81", "#dce6ee"
    fig = plt.figure(figsize=(14, 9.1), facecolor="#fbfcfe", dpi=154)
    fig.text(
        0.045,
        0.941,
        "AR09   /   How the same VAE performs across three tasks",
        weight="bold",
        fontsize=21,
        color=ink,
    )
    fig.text(
        0.045,
        0.896,
        "Two-hour local VAEs and the released FLUX.2 reference     ·     32 channels at 8× compression     ·     RGB     ·     One training seed",
        fontsize=12,
        color=muted,
    )
    table = fig.add_axes((0.043, 0.555, 0.916, 0.305))
    table.set_axis_off()
    columns = (
        "Representation",
        "Roundtrip\npatch FID ↓",
        "5-min DiT\nFID ↓",
        "Steppe 2×\npatch FID ↓",
        "Steppe 2×\nFID ↓",
        "Steppe 2×\nPSNR ↑",
        "Encode + decode\nms ↓",
    )
    coordinates = (0.005, 0.305, 0.422, 0.567, 0.692, 0.805, 0.984)
    for j, (x, label) in enumerate(zip(coordinates, columns, strict=True)):
        table.text(
            x,
            0.906,
            label,
            ha="right" if j else "left",
            va="center",
            weight="bold",
            fontsize=11.4,
            color=ink,
        )
    numbers = []
    for name in order:
        vae, score = recon[name], up[name]
        assert int(vae["dit_steps"]) == 15136
        numbers.append(
            [
                float(vae["patch_fid"]),
                float(vae["dit_fid_5min"]),
                float(score["patch_fid"]),
                float(score["fid"]),
                float(score["psnr"]),
                sum(float(vae[k + "_latency_ms_mean"]) for k in ("encode", "decode")),
            ]
        )
    values = np.asarray(numbers)
    best = np.argmin(values * np.array([1, 1, 1, 1, -1, 1]), axis=0)
    for i, (label, color) in enumerate(zip(labels, colors, strict=True)):
        y = 0.689 - 0.184 * i
        table.axhline(y + 0.094, color=rule, linewidth=0.9)
        table.text(0.005, y, label, va="center", weight="bold", color=color, fontsize=12.4)
        for j, (x, fmt) in enumerate(
            zip(coordinates[1:], (".4f", ".1f", ".4f", ".3f", ".2f", ".1f"), strict=True)
        ):
            table.text(
                x,
                y,
                format(values[i, j], fmt),
                va="center",
                ha="right",
                color=color if best[j] == i else ink,
                fontsize=13.7,
                weight="bold" if best[j] == i else "normal",
            )
    table.set_xlim(0, 1)
    table.set_ylim(0, 1)
    table.axhline(0.045, color=rule, linewidth=1)
    left = fig.add_axes((0.09, 0.193, 0.385, 0.276))
    right = fig.add_axes((0.595, 0.193, 0.355, 0.276))
    for axis, title in [
        (left, "Patch quality by source detail"),
        (right, "Where latent errors become visible"),
    ]:
        axis.set_title(title, fontsize=14.2, weight="bold", pad=16, color=ink, loc="left")
        axis.grid(axis="y", color=rule)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=8, colors=muted, labelsize=10.6)
    left.axhline(0, color=colors[0], ls="--", lw=1.5)
    for i, name in enumerate(order):
        if i:
            records = [r for r in hff if r["name"] == name]
            assert [r["group"] for r in records] == list(range(1, 6))
            left.errorbar(
                np.arange(1, 6) + (i - 2) * 0.05,
                [r["kid_delta"] for r in records],
                yerr=[r["kid_se"] for r in records],
                marker="o",
                color=colors[i],
                capsize=3,
                linewidth=2,
                markersize=5,
            )
        points = [
            float(
                next(
                    row["value"]
                    for row in edges
                    if row["name"] == name
                    and row["mode"] == mode
                    and row["metric"] == "edge_pct"
                    and row["reference"] == "vs_white"
                )
            )
            for mode in ("white", "steppe")
        ]
        right.plot([i, i], points, c=colors[i], lw=2.5)
        right.scatter(
            [i],
            [points[0]],
            edgecolors=colors[i],
            facecolors="white",
            linewidths=2,
            s=84,
            zorder=3,
            label="Gaussian noise" if i == 0 else None,
        )
        right.scatter(
            [i],
            [points[1]],
            color=colors[i],
            s=56,
            zorder=4,
            marker="D",
            label="Steppe error" if i == 0 else None,
        )
    left.set_xticks(range(1, 6), ["Lowest", "2", "3", "4", "Highest"])
    left.set_xlabel(
        "Ground-truth HFF quintile   ·   200 photos each", color=muted, labelpad=10, fontsize=10.7
    )
    left.set_ylabel("Patch KID change vs FLUX.2  × 10⁶   ↓", color=ink, labelpad=10, fontsize=11.1)
    left.set_ylim(-320, 1200)
    right.set_xticks(range(4), ["FLUX.2", "0132", "0133", "0130"])
    for tick, color in zip(right.get_xticklabels(), colors, strict=True):
        tick.set_color(color)
        tick.set_weight("bold")
    right.set_xlim(-0.48, 3.48)
    right.set_ylim(11, 46)
    right.set_yticks(range(15, 46, 5))
    right.set_ylabel("RGB error energy on edges (%)", color=ink, labelpad=9, fontsize=11.1)
    right.legend(
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.128),
        loc="upper center",
        fontsize=10.6,
        labelcolor=muted,
    )
    fig.text(
        0.045,
        0.063,
        "Axis v1 1k, 1024²   ·   VAE posterior means   ·   Steppe 47.6M, 30 Euler steps, shift 2, T1, no HFF   ·   DiT trained on Imagenette 128² for 15,136 updates.",
        fontsize=10.3,
        color=muted,
    )
    fig.text(
        0.045,
        0.028,
        "KID bars show one paired jackknife SE. Edge test uses 128 photos and 10% latent RMS in both cases. Time sums the mean VAE encode and decode latencies.",
        fontsize=10.3,
        color=muted,
    )
    target = IMAGES / "three-tasks.png"
    fig.savefig(target)
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    if args.report_only:
        report(args.names)
        plot()
    else:
        for name in args.names:
            evaluate(name, args.smoke)
