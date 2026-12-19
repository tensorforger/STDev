"""Static, print-ready summaries independent of the interactive explorer."""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from stdev.pipelines.ayvae.pretrain.config import AXIS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlas import patch_image, read
from summarize import PRIMARY, ROOT, load

INK = "#112d42"
MUTED = "#496275"
LIGHT = "#d7e1e7"
TEAL = "#00766e"
BLUE = "#3555a0"
RUST = "#b8532e"
THERMAL = LinearSegmentedColormap.from_list(
    "thermal", ["#253158", "#2d5494", "#287ca5", "#1aa7a7", "#5dc5a5", "#bade9c", "#fee797"]
)
SIGNED = LinearSegmentedColormap.from_list(
    "two directions", ["#263f80", "#4183b4", "#add7df", "#f4f2df", "#efc28c", "#df743f", "#9e302d"]
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": LIGHT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def page(title: str, subtitle: str, number: int) -> Figure:
    fig = plt.figure(figsize=(15, 12), facecolor="white")
    fig.text(
        0.045,
        0.957,
        "STEPPE    /    AYVAE       •       MODEL INTERNALS",
        fontsize=11,
        weight="bold",
        color=TEAL,
    )
    fig.text(
        0.955,
        0.957,
        "HOUR 20     /     STEP 95,608     /     EMA",
        fontsize=11,
        ha="right",
        weight="bold",
        color=MUTED,
    )
    fig.text(0.043, 0.902, title, fontsize=28, weight="bold")
    fig.text(0.045, 0.867, subtitle, fontsize=12.3, color=MUTED)
    fig.add_artist(
        Rectangle((0.045, 0.844), 0.91, 0.0012, transform=fig.transFigure, fc=LIGHT, ec="none")
    )
    fig.add_artist(
        Rectangle((0.045, 0.059), 0.91, 0.001, transform=fig.transFigure, fc=LIGHT, ec="none")
    )
    fig.text(
        0.045,
        0.029,
        "Steppe–AyVAE    /    ayvae_pretrain_v1     •     502.3M parameters     •     Component numbers start at 1",
        color=MUTED,
        fontsize=10,
    )
    fig.text(0.955, 0.029, f"{number:02d}", ha="right", color=TEAL, fontsize=11, weight="bold")
    return fig


def plot_field(
    fig: Figure,
    x: float,
    y: float,
    width: float,
    values: np.ndarray,
    cmap: object = None,
    norm: Normalize | None = None,
) -> None:
    ax = fig.add_axes((x, y, width, width * 1.25))
    ax.imshow(
        values, cmap=cmap, interpolation="nearest" if values.ndim == 2 else "antialiased", norm=norm
    )
    ax.set_axis_off()


def feature_page(tables: Path) -> Figure:
    directory = PRIMARY / "features"
    fields = read(tables / "features.csv")
    data = np.load(directory / "panel.npz")
    fig = page(
        "Single channels track edge direction and fine detail",
        "Three individual MLP channels, measured before the first denoising update. The model sees a 512 px input and a pure-noise target.",
        1,
    )
    for x, label in zip(
        (0.045, 0.238, 0.431, 0.642),
        ("AXIS INPUT", "CHANNEL RESPONSE", "IMAGE MEASUREMENT", "HELD-OUT EVIDENCE"),
        strict=True,
    ):
        fig.text(x, 0.81, label, fontsize=10.5, weight="bold", color=TEAL)
    examples = [
        (120, 6, "Edge direction", "Horizontal", "Vertical"),
        (183, 7, "Diagonal direction", "Backslash", "Slash"),
        (248, 4, "Fine detail", "Less", "More"),
    ]
    for i, (idx, j, title, left, right) in enumerate(examples):
        row = fields[j]
        pos = list(data["indices"]).index(idx)
        pixels = cv2.cvtColor(
            cv2.imread(str(AXIS / "low_resolution" / f"{idx:04d}.png")), cv2.COLOR_BGR2RGB
        )
        bottom = 0.59 - 0.225 * i
        plot_field(fig, 0.045, bottom, 0.165, pixels)
        for x, values in zip(
            [0.238, 0.431],
            [
                np.sign(row["discovery"]) * data["activity"][pos, :, :, j],
                data["fields"][pos, :, :, j],
            ],
            strict=True,
        ):
            vmin, vmax = np.quantile(values[1:-1, 1:-1], [0.03, 0.97])
            plot_field(fig, x, bottom, 0.165, values, SIGNED, Normalize(vmin, vmax, clip=True))
        fig.text(0.642, bottom + 0.178, title, fontsize=17, weight="bold")
        fig.text(
            0.642,
            bottom + 0.15,
            f"Axis {idx:04d}    /    Block {row['layer']:.0f}    /    Channel {row['unit']:.0f}",
            fontsize=11,
            color=MUTED,
        )
        fig.text(
            0.642,
            bottom + 0.108,
            f"Partial r   {row['r']:+.3f}",
            fontsize=17,
            weight="bold",
            color=TEAL,
        )
        fig.text(
            0.642,
            bottom + 0.079,
            f"95% interval  {row['low']:+.3f} to {row['high']:+.3f}",
            fontsize=11.5,
        )
        fig.text(
            0.642,
            bottom + 0.053,
            f"Shifted  {row['shifted']:+.3f}     •     New noise  {row['alternate']:+.3f}",
            fontsize=11.5,
        )
        strip = fig.add_axes([0.642, bottom + 0.025, 0.275, 0.009])
        strip.imshow(np.linspace(0, 1, 256)[None, :], cmap=SIGNED, aspect="auto")
        strip.set_axis_off()
        fig.text(0.642, bottom + 0.003, left, fontsize=10.5, color=BLUE)
        fig.text(0.917, bottom + 0.003, right, ha="right", fontsize=10.5, color=RUST)
    fig.text(
        0.045,
        0.104,
        "The response colors are reversed for these negatively correlated channels. Each map uses its own 3rd to 97th percentile range.",
        fontsize=11.3,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.078,
        "128 independent test images, separate from the examples. Correlations control for color, contrast, edge energy, location and window phase.",
        fontsize=11.3,
        color=MUTED,
    )
    return fig


def head_page(tables: Path) -> Figure:
    summary = load(tables / "summary.json")
    heads = read(tables / "heads.csv")
    counts = summary["head_counts"]
    fig = page(
        "Where the heads look and what they contribute",
        "Normalized attention entropy on 96 mixed validation pairs and the change in velocity loss on an independent set of full images.",
        2,
    )
    for x, key, title in (
        (0.065, "entropy", "Attention spread"),
        (0.555, "delta", "Effect of removing one head"),
    ):
        ax = fig.add_axes([x, 0.205, 0.386, 0.547])
        values = np.array([row[key] for row in heads]).reshape(24, 18)
        if key == "entropy":
            color = THERMAL
            norm = Normalize(0.6, 1)
            caption = "1 means uniform attention across 64 valid keys."
        else:
            color = SIGNED
            norm = matplotlib.colors.AsinhNorm(linear_width=0.00004, vmin=-0.002, vmax=0.002)
            caption = "Red indicates higher velocity loss after removal."
        p = ax.imshow(values, aspect="auto", cmap=color, norm=norm, interpolation="nearest")
        ax.set_xticks(range(18), range(1, 19), fontsize=9)
        ax.xaxis.tick_top()
        ax.set_yticks(range(24), range(1, 25), fontsize=9)
        ax.set_xticks(np.arange(0.5, 18, 1), minor=True)
        ax.set_yticks(np.arange(0.5, 24, 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.3)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_ylabel("Transformer block", labelpad=8)
        fig.text(x, 0.803, title, fontsize=16, weight="bold")
        fig.text(x + 0.385, 0.804, "HEAD  →", color=TEAL, fontsize=10, weight="bold", ha="right")
        scale = fig.add_axes([x, 0.168, 0.386, 0.014])
        bar = fig.colorbar(p, cax=scale, orientation="horizontal")
        if key == "delta":
            bar.set_ticks([-0.002, -0.0002, -0.00004, 0, 0.00004, 0.0002, 0.002])
            bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 1e6:.0f}"))
            caption += "  Units of 10⁻⁶."
        bar.ax.tick_params(labelsize=9)
        fig.text(x, 0.114, caption, fontsize=10.1, color=MUTED)
    fig.text(
        0.045,
        0.077,
        f"{counts['positive']} / 432 removals raised mean loss. Simultaneous 95% intervals support an increase for {counts['simultaneous_positive']} heads and a decrease for {counts['simultaneous_negative']}.",
        fontsize=11.8,
        color=INK,
    )
    return fig


def block_page(tables: Path) -> Figure:
    rows = read(tables / "blocks.csv")
    decode = {r["name"]: r for r in read(tables / "decoded.csv")}
    summary = load(tables / "summary.json")
    fig = page(
        "The cost of skipping each residual block",
        "S1 and S2 act on the source. B01–B24 are transformer blocks. Every row skips just one block with the remaining weights and noise fixed.",
        3,
    )
    masks = {r["name"]: r for r in read(tables / "alpha_blocks.csv")}
    panels = [
        ("loss", "Mixed RGBA loss", "Relative change  ·  %"),
        ("psnr", "Full image PSNR", "Axis  ·  change in dB"),
        ("crop_lpips", "Detail LPIPS", "Axis  ·  256 px crops"),
        ("mae", "Mask error", "Prism  ·  MAE change in %"),
    ]
    for k, (key, title, subtitle) in enumerate(panels):
        x = 0.067 + 0.237 * k
        ax = fig.add_axes([x, 0.163, 0.145, 0.579])
        fig.text(x, 0.795, title, weight="bold", fontsize=14.2)
        fig.text(x, 0.765, subtitle, fontsize=10.3, color=MUTED)
        if key == "loss":
            values, lo, hi = [
                np.array([r[attr] for r in rows])
                for attr in ("percent", "percent_low", "percent_high")
            ]
            ax.set_xscale("log")
            ax.set_xlim(max(lo.min() * 0.65, 0.005), hi.max() * 1.32)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        elif key == "mae":
            values, lo, hi = [
                np.array([masks[r["name"]][col] for r in rows])
                for col in ("mae_percent", "mae_percent_low", "mae_percent_high")
            ]
            ax.set_xscale("asinh", linear_width=4.0)
            ax.set_xticks([-3, 0, 5, 25, 150], ["−3", "0", "5", "25", "150"])
            ax.axvline(0, color=MUTED, lw=1)
        else:
            values, lo, hi = [
                np.array([decode[r["name"]][key + "_" + suffix] for r in rows])
                for suffix in ("delta", "low", "high")
            ]
            ax.axvline(0, color=MUTED, lw=1)
            if key == "psnr":
                ax.set_xscale("asinh", linear_width=0.13)
                ax.set_xticks([-4, -1, -0.15, 0, 0.2], ["−4", "−1", "−.15", "0", "+.2"])
            else:
                ax.set_xscale("asinh", linear_width=0.003)
                ax.set_xticks([0, 0.005, 0.03, 0.20], ["0", ".005", ".03", ".2"])
        ax.minorticks_off()
        for j, value in enumerate(values):
            worse = value < 0 if key == "psnr" else value > 0
            color = RUST if worse else BLUE
            ax.plot([lo[j], hi[j]], [j, j], color=color, lw=1.7)
            ax.scatter([value], [j], s=24, color=color, zorder=3)
            ax.text(
                1.04,
                j,
                [
                    f"{value:.2f}%",
                    f"{value:+.3f}" if abs(value) >= 0.0005 else "≈ 0",
                    f"{value:+.4f}" if abs(value) >= 0.00005 else "≈ 0",
                    f"{value:+.1f}%",
                ][k],
                va="center",
                transform=ax.get_yaxis_transform(),
                fontsize=9.4,
                color=color,
            )
        ax.set_yticks(np.arange(len(rows)), [r["name"] for r in rows])
        ax.tick_params(axis="both", labelsize=9.5, length=0, pad=6)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.axhline(1.5, c=INK, lw=0.6)
        ax.grid(which="major", axis="both", color=LIGHT, lw=0.6)
        ax.set_axisbelow(True)
    n = summary["full"]["samples"]
    fig.text(
        0.045,
        0.102,
        f"Orange marks a worse score. Lines show paired 95% intervals. Tests use {n} mixed images, 30 Axis cases and 96 Prism masks. Scales expand small changes.",
        fontsize=10.65,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.079,
        "Decoding uses four corrected Euler calls, shift 1.25, correction 0.55, seed 0 and null HFF. Higher LPIPS means greater perceptual distance from the target.",
        fontsize=10.65,
        color=MUTED,
    )
    return fig


def phase_page(tables: Path) -> Figure:
    summary = load(tables / "summary.json")
    records = {row["name"]: row for row in read(tables / "heads.csv")}
    example = records["B08.H14"]
    fig = page(
        "Seven heads favor the same 2×2 offset",
        "Each 2×2 group of output tokens corresponds to one source cell. Matching both row and column parity leaves 16 of the 64 possible keys.",
        4,
    )
    fig.text(0.045, 0.804, "Block 8  /  Head 14", fontsize=17, weight="bold")
    fig.text(
        0.955,
        0.805,
        "Average attention for query row 4, column 4    •    3,072 complete windows per snapshot",
        fontsize=11,
        ha="right",
        color=MUTED,
    )
    for j, (caption, folder, key) in enumerate(
        zip(
            ["Hour 1", "Hour 12", "Hour 20"],
            ["h01_ema", "h12_ema", "h20_ema"],
            ["h01_same_phase", "h12_same_phase", "same_phase"],
            strict=True,
        )
    ):
        x = 0.045 + 0.222 * j
        data = np.load(ROOT / folder / "attention_main.npz")["maps"][7, 13, 27].reshape(8, 8)
        ax = fig.add_axes([x, 0.527, 0.195, 0.24375])
        ax.imshow(data, cmap=THERMAL, norm=Normalize(0, 0.11), interpolation="none")
        ax.set_xticks(np.arange(-0.5, 8), minor=True)
        ax.set_yticks(np.arange(-0.5, 8), minor=True)
        ax.grid(which="minor", color="white", lw=0.65)
        ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
        ax.add_patch(Rectangle((2.56, 2.56), 0.88, 0.88, lw=2.2, ec="#f48142", facecolor="none"))
        for edge in ax.spines.values():
            edge.set_visible(False)
        fig.text(x, 0.496, caption, weight="bold", fontsize=13)
        fig.text(
            x + 0.195,
            0.496,
            f"{example[key] * 100:.1f}%",
            ha="right",
            weight="bold",
            color=TEAL,
            fontsize=15,
        )
    fig.text(0.725, 0.742, "Matching mass", fontsize=15, weight="bold")
    fig.text(
        0.725,
        0.706,
        "The percentages average every query.\nAn equal-weight head assigns 25%\nto matching positions.",
        fontsize=11.7,
        color=MUTED,
        va="top",
        linespacing=1.45,
    )
    fig.text(0.725, 0.594, "Weight for one key", fontsize=11.3)
    strip = fig.add_axes([0.725, 0.56, 0.207, 0.017])
    strip.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=THERMAL)
    strip.set_axis_off()
    fig.text(0.725, 0.535, "0%", fontsize=10.6, color=MUTED)
    fig.text(0.932, 0.535, "11%", fontsize=10.6, color=MUTED, ha="right")
    fig.text(0.725, 0.496, "Orange square = query", fontsize=11, color=RUST)
    fig.add_artist(
        Rectangle((0.045, 0.46), 0.91, 0.001, transform=fig.transFigure, fc=LIGHT, ec="none")
    )
    if "phase" in summary:
        phase = summary["phase"]
        mass = phase["source_mass"]
        fig.text(0.045, 0.414, "Change the source encoder output", fontsize=16, weight="bold")
        fig.text(
            0.045,
            0.381,
            "Mean matching mass across the seven heads on 64 Axis inputs",
            fontsize=10.4,
            color=MUTED,
        )
        methods = [
            ("intact", "Intact"),
            ("fixed_permutation", "Swap all cells alike"),
            ("independent_permutation", "Shuffle each cell"),
            ("spatial_mean", "Average each cell"),
        ]
        for k, (mode, title) in enumerate(methods):
            y = 0.327 - 0.054 * k
            fig.text(0.045, y, title, fontsize=11, va="center")
            value = mass[mode]["actual"]["mean"]
            fig.add_artist(
                Rectangle(
                    (0.20, y - 0.009),
                    0.195,
                    0.02,
                    transform=fig.transFigure,
                    fc="#edf1f5",
                    ec="none",
                )
            )
            fig.add_artist(
                Rectangle(
                    (0.20, y - 0.009),
                    0.195 * value,
                    0.02,
                    transform=fig.transFigure,
                    fc=TEAL if not k else BLUE,
                    ec="none",
                )
            )
            fig.add_artist(
                Rectangle(
                    (0.20 + 0.195 * 0.25, y - 0.012),
                    0.001,
                    0.026,
                    transform=fig.transFigure,
                    fc=INK,
                    ec="none",
                )
            )
            fig.text(0.409, y, f"{value:.1%}", va="center", fontsize=11.5, weight="bold")
        fig.text(
            0.045,
            0.107,
            "Each transformation preserves the mean within every cell.\nThe vertical tick marks the 25% uniform reference.",
            fontsize=10.4,
            color=MUTED,
            linespacing=1.35,
        )
        fig.text(0.508, 0.414, "Change all seven heads together", fontsize=16, weight="bold")
        fig.text(
            0.508,
            0.381,
            "64 full RGBA images for loss and 30 Axis images for PSNR",
            fontsize=10.4,
            color=MUTED,
        )
        decodes = {
            row["name"].partition("/")[0]: row
            for row in read(tables / "decoded.csv")
            if "+B06.H10" in row["name"]
        }
        for x, name in zip([0.508, 0.826, 0.95], ["Replacement", "Δ loss", "Δ PSNR"], strict=True):
            fig.text(
                x,
                0.336,
                name,
                fontsize=10.6,
                color=TEAL,
                weight="bold",
                ha="left" if x == 0.508 else "right",
            )
        for k, (method, title) in enumerate(
            [
                ("restrict", "Keep learned, matching"),
                ("same", "Average matching"),
                ("opposite", "Average opposite"),
                ("uniform", "Average all valid"),
            ]
        ):
            y = 0.299 - 0.043 * k
            fig.text(0.508, y, title, fontsize=11)
            fig.text(0.826, y, f"{phase['joint'][method]['delta']:+.6f}", fontsize=11, ha="right")
            if method in decodes:
                fig.text(
                    0.95, y, f"{decodes[method]['psnr_delta']:+.3f} dB", fontsize=11, ha="right"
                )
        fig.text(
            0.508,
            0.107,
            "The first three rules preserve equal support sizes. Opposite\nmeans changing both the row and the column parity.",
            fontsize=10.4,
            color=MUTED,
            linespacing=1.35,
        )
    return fig


def decoded_page(tables: Path) -> Figure:
    metrics = {row["name"]: row for row in read(tables / "decoded.csv")}
    fig = page(
        "What changes in the reconstructed image?",
        "Matched 256 px details from the fixed Axis panel. Every skip acts on all four sampling calls, starting from identical noise.",
        5,
    )
    images = [298, 354, 248, 438]
    names = ["intact", "B01", "B12", "B24", "target"]
    spacing = 0.185
    for j, (name, title) in enumerate(
        zip(names, ["Intact", "Skip B01", "Skip B12", "Skip B24", "Target"], strict=True)
    ):
        x = 0.045 + spacing * j
        fig.text(x, 0.801, title, fontsize=13, weight="bold", color=TEAL if j == 0 else INK)
        if name != "target":
            fig.text(
                x + 0.149,
                0.801,
                f"{metrics[name]['psnr']:.2f} dB",
                fontsize=10.8,
                color=MUTED,
                ha="right",
            )
    from stdev.pipelines.ayvae.pretrain.selection import FOCUS

    for file in sorted((PRIMARY / "rollout").glob("batch_*.npz")):
        data = np.load(file)
        for j, idx in enumerate(data["indices"]):
            if idx not in images:
                continue
            i = images.index(idx)
            bottom = 0.619 - 0.173 * i
            _, x, y = FOCUS[idx]
            target = cv2.imread(str(AXIS / "ground_truth" / f"{idx:04d}.png"))
            crop_list = data["crops"][j]
            for col, name in enumerate(names):
                crop = (
                    target[y - 128 : y + 128, x - 128 : x + 128, ::-1]
                    if name == "target"
                    else crop_list[list(data["names"]).index(name)]
                )
                plot_field(fig, 0.052 + spacing * col, bottom, 0.132, crop)
            fig.text(
                0.036,
                bottom + 0.082,
                f"{idx:04d}",
                rotation=90,
                fontsize=10.8,
                va="center",
                color=MUTED,
            )
    fig.text(
        0.045,
        0.071,
        "Column PSNR averages the 30 full images. All examples use the Ay teacher decoder, opaque inputs and null HFF. See the explorer for all 26 skips.",
        fontsize=10.7,
        color=MUTED,
    )
    return fig


def patch_page(tables: Path) -> Figure:
    fig = page(
        "Which input patches produce extreme responses?",
        "Each strip shows the highest or lowest mean channel activation over 48 × 48 input pixels, with one example per image in that strip.",
        6,
    )
    rows = read(tables / "patches.csv")
    features = read(tables / "features.csv")
    pictures = [
        (6, "Edge direction"),
        (7, "Diagonal direction"),
        (4, "Fine detail"),
        (9, "Periodicity"),
        (1, "Red versus blue"),
    ]
    for x, text in [
        (0.045, "POST-GELU CHANNEL"),
        (0.257, "HIGHEST RESPONSE"),
        (0.616, "LOWEST RESPONSE"),
    ]:
        fig.text(x, 0.803, text, color=TEAL, weight="bold", fontsize=11)
    for i, (j, title) in enumerate(pictures):
        f = features[j]
        name = f["name"]
        y = 0.684 - 0.125 * i
        fig.text(0.045, y + 0.051, title, fontsize=14.5, weight="bold")
        fig.text(
            0.045,
            y + 0.026,
            f"B{f['layer']:02.0f}  /  Channel {f['unit']:.0f}",
            fontsize=11,
            color=MUTED,
        )
        fig.text(
            0.045,
            y + 0.001,
            f"{'Partial r' if j >= 4 else 'r'}   {f['r']:+.3f}",
            fontsize=11.5,
            color=TEAL,
            weight="bold",
        )
        for x, side in [(0.257, "high"), (0.616, "low")]:
            group = [r for r in rows if r["side"] == side and r["name"] == name]
            for k, row in enumerate(group[:5]):
                left = x + k * 0.069
                plot_field(fig, left, y, 0.061, patch_image(row))
                fig.text(
                    left + 0.0305,
                    y - 0.019,
                    f"{row['axis']:04.0f}",
                    fontsize=9.3,
                    ha="center",
                    color=MUTED,
                )
    fig.text(
        0.045,
        0.109,
        "All 128 Axis test images were eligible. The patches were ranked on call 1 with null HFF, using the actual activation before any sign reversal.",
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.082,
        "Numbers identify the Axis image. A channel can respond to multiple properties. The reported correlations use every test image, including unshown regions.",
        fontsize=11,
        color=MUTED,
    )
    return fig


def opacity_page(tables: Path) -> Figure:
    fig = page(
        "One head responds strongly to opacity boundaries",
        "PrismLayersPro · 96 matched pairs. The opaque control replaces alpha in both source and target while holding RGB, time, noise and HFF fixed.",
        7,
    )
    tests = {r["name"]: r for r in read(tables / "opacity.csv")}
    chosen = tests["B19.H13"]
    heading = [
        ("AY OPACITY", "White is opaque"),
        ("B19.H13", "Native RGBA"),
        ("B19.H13", "Opaque control"),
        ("B03.H16", "Native RGBA"),
    ]
    for j, (a, b) in enumerate(heading):
        x = 0.045 + 0.144 * j
        fig.text(x, 0.806, a, weight="bold", fontsize=11, color=TEAL)
        fig.text(x, 0.78, b, fontsize=10.5, color=MUTED)
    examples = []
    for file in sorted((PRIMARY / "opacity").glob("batch_*.npz")):
        with np.load(file) as data:
            if data["opacity"].std() > 0.2:
                examples.append((data["edge_fraction"][0], file))
    examples.sort()
    for i, quantile in enumerate((0.15, 0.50, 0.85)):
        share, file = examples[round(quantile * (len(examples) - 1))]
        data = np.load(file)
        changes = data["changes"]
        fields = (data["opacity"], changes[0, 0], changes[0, 1], changes[1, 0])
        y = 0.582 - 0.194 * i
        for j, value in enumerate(fields):
            plot_field(
                fig,
                0.045 + 0.144 * j,
                y,
                0.131,
                value.astype(float),
                "gray" if j == 0 else THERMAL,
                Normalize(0, 1 if j == 0 else 0.25, clip=True),
            )
        fig.text(
            0.044,
            y + 0.081,
            f"{share:.1%}",
            ha="right",
            rotation=90,
            color=MUTED,
            fontsize=10,
            va="center",
        )
    strip = fig.add_axes([0.188, 0.155, 0.42, 0.015])
    strip.imshow(np.linspace(0, 1, 256)[None, :], cmap=THERMAL, aspect="auto")
    strip.set_axis_off()
    fig.text(0.188, 0.133, "0", fontsize=10, color=MUTED)
    fig.text(0.608, 0.133, "0.25+", fontsize=10, ha="right", color=MUTED)
    fig.text(
        0.395,
        0.131,
        "Change in predicted alpha velocity · RMS",
        fontsize=10.1,
        ha="center",
        color=MUTED,
    )
    x = 0.644
    fig.text(x, 0.797, "Remove block 19, head 13", fontsize=16, weight="bold")
    fig.text(x, 0.757, "Change in alpha velocity loss", fontsize=11, color=MUTED)
    for j, (name, key) in enumerate([("Native alpha", "native"), ("Opaque alpha", "opaque")]):
        y = 0.711 - 0.039 * j
        fig.text(x, y, name, fontsize=12)
        fig.text(
            0.944,
            y,
            f"{chosen[key + '_alpha_delta']:+.7f}",
            ha="right",
            fontsize=13,
            weight="bold",
            color=TEAL,
        )
    fig.text(x, 0.617, "RMS change in predicted velocity", fontsize=11, color=MUTED)
    for j, (name, key) in enumerate(
        [
            ("Alpha near edges", "edge"),
            ("Alpha elsewhere", "outside"),
            ("Alpha, all pixels", "alpha"),
            ("RGB, all pixels", "rgb"),
        ]
    ):
        y = 0.574 - 0.036 * j
        fig.text(x, y, name, fontsize=11.5)
        fig.text(
            0.944,
            y,
            f"{chosen['native_' + key + '_rms']:.4f}",
            ha="right",
            fontsize=12.5,
            weight="bold",
            color=TEAL,
        )
    ratio = chosen["native_edge_rms"] / chosen["native_outside_rms"]
    fig.text(x, 0.402, f"{ratio:.2f}× stronger near boundaries", weight="bold", fontsize=14)
    fig.text(
        x,
        0.35,
        "The same edit has little impact on the RGB loss.\nB03.H16 is a color-sensitive comparison head.",
        fontsize=10.6,
        color=MUTED,
        linespacing=1.5,
    )
    if (tables / "alpha_decode.csv").exists():
        rows = {r["name"]: r for r in read(tables / "alpha_decode.csv")}
        fig.text(x, 0.288, "Decoded mask error", fontsize=14, weight="bold")
        fig.text(x, 0.254, "Mean absolute error vs decoded Ay target", fontsize=10.6, color=MUTED)
        for j, (k, title) in enumerate(
            [
                ("intact", "Intact"),
                ("B19.H13", "Remove B19.H13"),
                ("B19.H13+B20.H06", "Also remove B20.H06"),
            ]
        ):
            y = 0.214 - 0.035 * j
            fig.text(x, y, title, fontsize=11.2)
            fig.text(
                0.944,
                y,
                f"{rows[k]['mae']:.6f}",
                ha="right",
                fontsize=12,
                weight="bold",
                color=TEAL,
            )
    fig.text(
        0.045,
        0.087,
        "Rows show increasing fractions of boundary tokens. Edge statistics use 95 nondegenerate masks. Decoded masks use four corrected Euler calls and null HFF.",
        fontsize=10.6,
        color=MUTED,
    )
    return fig


def mixing_page(tables: Path) -> Figure:
    fig = page(
        "Nearly equal attention weights can still matter",
        "The left panel changes one head at a time. The right panel changes 17 nearly uniform heads in B24 together, keeping H02 intact.",
        8,
    )
    summary = load(tables / "summary.json")
    subset = [r for r in read(tables / "routing.csv") if str(r["near_uniform"]) == "True"]
    assert len(subset) == 22
    fig.text(0.045, 0.795, "Heads with entropy above 0.99", weight="bold", fontsize=16)
    fig.text(
        0.045, 0.762, "64 mixed images    /    Δ velocity MSE × 10⁶", fontsize=10.8, color=MUTED
    )
    ax = fig.add_axes([0.111, 0.187, 0.324, 0.547])
    ax.axvline(0, color=INK, linewidth=1)
    for j, r in enumerate(subset):
        for field, dy, color in [("zero", -0.16, RUST), ("uniform", 0.16, TEAL)]:
            value, lo, hi = [r[field + "_" + k] * 1e6 for k in ("delta", "low", "high")]
            ax.plot([lo, hi], [j + dy, j + dy], color=color, lw=1)
            ax.scatter(value, j + dy, s=16, c=color, zorder=3)
    ax.set_yticks(range(len(subset)), [r["name"] for r in subset])
    ax.tick_params(axis="both", labelsize=9.4, length=0, pad=7)
    ax.set_ylim(len(subset) - 0.37, -0.60)
    ax.grid(axis="both", color=LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axhline(4.5, color=INK, lw=0.5)
    fig.text(0.045, 0.123, "●   Remove head", color=RUST, weight="bold", fontsize=10.8)
    fig.text(
        0.226, 0.123, "●   Use equal attention weights", color=TEAL, weight="bold", fontsize=10.8
    )
    fig.text(
        0.045,
        0.085,
        "Error bars are pointwise 95% image bootstrap intervals.",
        fontsize=10.7,
        color=MUTED,
    )
    x = 0.508
    fig.text(x, 0.795, "What carries the signal in B24?", weight="bold", fontsize=16)
    fig.text(
        x,
        0.762,
        "96 independent mixed images    /    Positive changes mean worse loss.",
        fontsize=10.6,
        color=MUTED,
    )
    if (tables / "late_edits.csv").is_file():
        cases = {r["name"]: r for r in read(tables / "late_edits.csv")}
        for xpos, label in [(x, "Replace the learned output"), (0.84, "Δ MSE"), (0.95, "Δ RMS")]:
            fig.text(
                xpos,
                0.714,
                label,
                color=TEAL,
                fontsize=10.5,
                weight="bold",
                ha="left" if xpos == x else "right",
            )
        rules = [
            ("exact", "FP32 recomputation"),
            ("zero", "Remove all 17"),
            ("uniform", "Uniform window average"),
            ("deviation", "Keep deviation from average"),
            ("linear", "First-order softmax"),
            ("position", "Only position bias"),
            ("content", "Only QK logits"),
            ("shuffle", "Reassign query positions"),
            ("swap", "Swap weights across heads"),
        ]
        for i, (key, name) in enumerate(rules):
            y = 0.674 - i * 0.0375
            weight = "bold" if key in ("uniform", "linear") else "normal"
            fig.text(x, y, name, fontsize=10.8, weight=weight)
            fig.text(
                0.84, y, f"{cases[key]['delta']:+.7f}", ha="right", fontsize=10.7, weight=weight
            )
            fig.text(
                0.95, y, f"{cases[key]['change_rms']:.5f}", ha="right", fontsize=10.7, weight=weight
            )
        variation = summary["late"]["variation"]["mean"]
        fig.text(
            x,
            0.305,
            f"Only {variation:.1%} of the probability mass shifts",
            fontsize=14,
            weight="bold",
        )
        fig.text(
            x,
            0.233,
            "This is the mean total variation from uniform over valid keys.\nThe first-order approximation adds a correction proportional\nto each key’s logit minus the mean valid logit.",
            fontsize=10.8,
            color=MUTED,
            linespacing=1.45,
        )
    r = summary["routing"]
    fig.text(x, 0.173, "The most similar pair also interacts", weight="bold", fontsize=14)
    joint = r["groups"]["B03.H16+B03.H17"]["delta"]
    extra = r["pair_interaction"]["mean"]
    fig.text(
        x,
        0.094,
        f"On the 64-image set, removing B03.H16 and H17 together\nraised loss by {joint:.6f}. This is {extra:.6f} more than the sum\nof both single edits. Their output CKA was 0.856.",
        fontsize=10.8,
        color=MUTED,
        linespacing=1.45,
    )
    return fig


def grid_page(tables: Path) -> Figure:
    """Separate errors at the latent token period from effects on the rest of the image."""
    from grid import component

    from stdev.pipelines.ayvae.pretrain.selection import FOCUS

    values = {r["name"]: r for r in read(tables / "grid.csv")}
    split = "B01.A" in values
    edits = ["intact", "B01.A", "B01.F", "B01"] if split else ["intact", "S1", "S2", "B01"]
    labels = (
        ["Intact", "Skip B01 attention", "Skip B01 MLP", "Skip all of B01"]
        if split
        else ["Intact", "Skip S1", "Skip S2", "Skip B01"]
    )
    path = ROOT / ("grid.npz" if tables.name == "tables" else "preview_grid.npz")
    with np.load(path) as data:
        keys = list(data["names"])
        tiles = component(data["errors"][:, [keys.index(n) for n in edits]], 8)
    scores = np.sqrt(np.mean(tiles[:, 3] ** 2, axis=(1, 2, 3)))
    ordinal = np.argsort(scores)[len(scores) // 2]
    index = list(FOCUS)[ordinal]
    example = FOCUS[index][0].replace("_", " ")
    crops = {}
    for suffix in ("", "_branches") if split else ("",):
        with np.load(PRIMARY / ("rollout" + suffix) / f"batch_{ordinal // 2 * 2:02d}.npz") as data:
            assert data["indices"][ordinal % 2] == index
            for name, rgb in zip(data["names"], data["crops"][ordinal % 2], strict=True):
                crops[name] = rgb[64:192, 64:192]

    fig = page(
        "Skipping the first transformer block leaves 8-pixel stripes",
        f"Axis {index:04d}   /   {example}   •   The 128 × 128 center of a fixed detail crop. This case is near the median for the stripe strength after skipping B01.",
        9,
    )
    positions = [0.045, 0.278, 0.511, 0.744]
    limit = 15.0
    for j, (x, name, title) in enumerate(zip(positions, edits, labels, strict=True)):
        fig.text(x, 0.805, title, fontsize=15.0, weight="bold")
        plot_field(fig, x, 0.523, 0.211, crops[name])
        fig.text(
            x, 0.497, f"Crop PSNR   {values[name]['crop_psnr']:.2f} dB", fontsize=11.5, color=MUTED
        )
        pattern = tiles[:, j].mean((0, 3))
        plot_field(fig, x, 0.253, 0.115, pattern, SIGNED, Normalize(-limit, limit))
        for y, heading, field in [
            (0.374, "Per image", "period8_rms"),
            (0.294, "Shared", "period8_coherent"),
        ]:
            fig.text(x + 0.127, y, heading, color=MUTED, fontsize=10.0)
            fig.text(x + 0.127, y - 0.027, f"{values[name][field]:.3f}", weight="bold", fontsize=14)
    fig.text(0.045, 0.435, "Error at the 8-pixel period", weight="bold", fontsize=14)
    fig.text(
        0.315,
        0.435,
        "Same scale in all four maps. Red is too bright and blue is too dark.",
        fontsize=11,
        color=MUTED,
    )
    bar = fig.add_axes([0.769, 0.438, 0.171, 0.010])
    colorbar = fig.colorbar(
        matplotlib.cm.ScalarMappable(Normalize(-limit, limit), SIGNED),
        cax=bar,
        orientation="horizontal",
        ticks=[-15, 0, 15],
    )
    colorbar.ax.tick_params(length=2, labelsize=8.5, pad=1)
    fig.text(
        0.045,
        0.217,
        "All scores cover the same 30 Axis details at 256 × 256. The maps average signed RGB errors by pixel position within an 8 × 8 tile.",
        fontsize=11.1,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.193,
        "RMS error is in 8-bit levels. Per image averages 30 RMS values. Shared measures RMS after averaging aligned errors, keeping all three colors.",
        fontsize=11.1,
        color=MUTED,
    )
    entry = values["B01"]
    share = entry["aligned_mse_reduction"] / (entry["crop_mse"] - values["intact"]["crop_mse"])
    fig.text(
        0.045,
        0.149,
        "How much of the damage is the same across images?",
        weight="bold",
        fontsize=14,
    )
    fig.text(
        0.045,
        0.119,
        f"After skipping B01, subtracting a fixed pattern estimated from the other 29 crops reduces the excess crop MSE by {share:.1%}. It helps {entry['aligned_improved']:.0f} of 30 images.",
        fontsize=11.8,
    )
    fig.text(
        0.045,
        0.090,
        f"Moving that pattern four pixels down helps {entry['shifted_improved']:.0f} of 30. The 8-pixel period is the width of one Ay token. The 2 × 2 token pattern on page 4 spans 16 pixels.",
        fontsize=11.2,
    )
    return fig


def offset_page(tables: Path) -> Figure:
    """Compare the same-slot routing rule to a slot label and to static filters on new images."""
    edits = {r["name"]: r for r in read(tables / "offsets.csv")}
    weights = {r["name"]: r for r in read(tables / "relative.csv")}
    metadata = load(tables / "summary.json")
    heads = [r for r in read(tables / "heads.csv") if r["same_phase"] > 0.90]
    assert len(heads) == 7
    strength = metadata["attention"]["mixed"]["strongest"]
    observed = metadata["offsets"]["baseline"]["mean"]
    fig = page(
        "The same position carries different information in each cell",
        "Seven heads, 64 new mixed RGBA images. A shared position label explains little of the benefit. Which values get mixed matters.",
        10,
    )
    maps = np.load(PRIMARY / "attention_main.npz")["maps"]
    example = maps[7, 13, 18].reshape(8, 8)
    y, x = np.indices((8, 8))
    same = (x % 2 == 0) & (y % 2 == 0)
    for xpos, title, values in [
        (0.045, "Source cells", None),
        (0.244, "B08.H14", example),
        (0.443, "Equal matches", same / 16),
    ]:
        ax = fig.add_axes([xpos, 0.563, 0.178, 0.2225])
        if values is not None:
            ax.imshow(values, cmap=THERMAL, interpolation="nearest", vmin=0, vmax=example.max())
        else:
            ax.imshow(
                same.astype(float),
                interpolation="nearest",
                cmap=LinearSegmentedColormap.from_list("slots", ["#edf3f6", TEAL]),
                vmin=0,
                vmax=1,
            )
        for t in range(9):
            ax.axhline(
                t - 0.5,
                lw=1.6 if t % 2 == 0 else 0.5,
                color=("#718792" if values is None else "white"),
                alpha=0.85 if t % 2 == 0 else 0.25,
            )
            ax.axvline(
                t - 0.5,
                lw=1.6 if t % 2 == 0 else 0.5,
                color=("#718792" if values is None else "white"),
                alpha=0.85 if t % 2 == 0 else 0.25,
            )
        ax.add_patch(
            Rectangle(
                (1.54, 1.54),
                0.92,
                0.92,
                fill=True if values is None else False,
                fc="#df743f",
                ec="#e45f1b",
                lw=2.4,
            )
        )
        ax.set_axis_off()
        fig.text(xpos, 0.800, title, weight="bold", fontsize=13)
    fig.text(
        0.045,
        0.535,
        "The orange square is the query. Each group of four positions is one source cell.",
        fontsize=10.8,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.512,
        f"Both use 0 to {example.max():.1%}. The center map averages 3,072 interior windows.",
        fontsize=10.8,
        color=MUTED,
    )
    fig.text(0.66, 0.8, "Across all seven heads", weight="bold", fontsize=14)
    for j, (heading, amount) in enumerate(
        [
            ("Matching slot in adjacent cells", strength["same_adjacent"]),
            ("Matching slot in farther cells", strength["same_distant"]),
            ("Query itself", strength["self"]),
            ("Other slots of the query cell", strength["other_slots"]),
            ("Other slots of other cells", 1 - strength["same_phase"] - strength["other_slots"]),
        ]
    ):
        row = 0.756 - j * 0.037
        fig.text(0.66, row, heading, color=MUTED, fontsize=11.3)
        fig.text(0.951, row, f"{amount:.2%}", ha="right", fontsize=11.6, weight="bold", color=INK)
    fig.text(
        0.66,
        0.54,
        f"{strength['same_phase'] - strength['self']:.1%}  goes to matches in other cells.",
        weight="bold",
        fontsize=12.6,
        color=TEAL,
    )
    fig.text(0.66, 0.513, "A uniform head gives them 23.4%.", fontsize=11.1, color=MUTED)
    fig.add_artist(
        Rectangle((0.045, 0.487), 0.91, 0.001, ec="none", fc=LIGHT, transform=fig.transFigure)
    )
    fig.text(
        0.045, 0.449, "How much of the seven heads’ benefit survives?", weight="bold", fontsize=15
    )
    rows = [
        ("restrict", "Learned weights on matching slots"),
        ("empirical", "Fixed mean attention matrix"),
        ("same", "Average of matching slots"),
        ("spaced5", "5 × 5 mean, dilation 2"),
        ("other_cells", "Matching slots, excluding self"),
        ("spaced3", "3 × 3 mean, dilation 2"),
        ("additive", "Image mean + cell and slot terms"),
        ("uniform", "Uniform attention"),
        ("fixed_phase", "Image mean + fixed slot label"),
    ]
    ax = fig.add_axes([0.305, 0.155, 0.255, 0.268])
    ax.set_xlim(0, 100)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_yticks(range(len(rows)), [label for key, label in rows])
    ax.tick_params(length=0, pad=6, labelsize=10.7)
    ax.grid(axis="x", color=LIGHT, lw=0.65)
    ax.set_axisbelow(True)
    for j, (key, label) in enumerate(rows):
        active = edits[key]
        value = active["retained"] * 100
        ax.barh(j, value, height=0.62, color=TEAL if j < 3 else "#557ab3", zorder=2)
        ax.plot(
            [active["retained_low"] * 100, active["retained_high"] * 100],
            [j, j],
            lw=2.1,
            color=INK,
            solid_capstyle="round",
        )
        ax.text(
            1.035,
            j,
            f"{value:.1f}%",
            va="center",
            transform=ax.get_yaxis_transform(),
            weight="bold",
            fontsize=10,
        )
    fig.text(0.66, 0.449, "Change only the bias table", weight="bold", fontsize=14.7)
    fig.text(0.66, 0.412, "Position rule", weight="bold", color=MUTED, fontsize=10.0)
    fig.text(0.951, 0.412, "Retained", weight="bold", color=MUTED, ha="right", fontsize=10.0)
    for j, (key, title) in enumerate(
        [
            ("remove_bias", "No position bias"),
            ("soft_075", "Matching slots +0.75"),
            ("soft_150", "Matching slots +1.50"),
            ("opposite_150", "Opposite slots +1.50"),
            ("subtract_150", "Learned, matches −1.50"),
        ]
    ):
        ypos = 0.381 - 0.034 * j
        fig.text(0.66, ypos, title, fontsize=11.2)
        fig.text(
            0.951, ypos, f"{weights[key]['retained']:.1%}", ha="right", weight="bold", fontsize=11.2
        )
    fig.text(0.66, 0.19, "Next training test", color=TEAL, weight="bold", fontsize=12)
    fig.text(0.66, 0.164, "Start one head in selected middle blocks", fontsize=11.2)
    fig.text(0.66, 0.142, "at +0.75 on matches. Keep the table trainable.", fontsize=11.2)
    fig.text(
        0.045,
        0.099,
        f"Intact velocity MSE {observed:.6f}. Removing all seven adds {edits['zero']['delta']:.6f}. Retained benefit is one minus the fraction of this loss increase incurred by each edit.",
        color=MUTED,
        fontsize=10.6,
    )
    fig.text(
        0.045,
        0.076,
        "The bars show averages with paired 95% intervals. Each comparison uses the same noise and conditioning. Training gains remain untested.",
        color=MUTED,
        fontsize=10.6,
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    tables = ROOT / ("preview" if args.preview else "tables")
    directory = ROOT / ("draft" if args.preview else "figures")
    directory.mkdir(parents=True, exist_ok=True)
    functions = [feature_page, head_page]
    if (tables / "block_effects.csv").is_file():
        functions.append(block_page)
    if "h01" in load(tables / "summary.json")["attention"]:
        functions.append(phase_page)
    if (tables / "decoded.csv").is_file() and (PRIMARY / "rollout" / "batch_28.npz").exists():
        functions.append(decoded_page)
    functions.append(patch_page)
    if (tables / "opacity.csv").exists():
        functions.append(opacity_page)
    if (tables / "routing.csv").exists():
        functions.append(mixing_page)
    if (tables / "grid.csv").exists():
        functions.append(grid_page)
    if (tables / "relative.csv").is_file():
        functions.append(offset_page)
    with backend_pdf.PdfPages(directory / "Steppe-AyVAE-internals.pdf") as document:
        for render in functions:
            figure = render(tables)
            figure.savefig(directory / (render.__name__ + ".png"), dpi=125)
            if args.preview:
                figure.savefig(directory / (render.__name__ + "_small.png"), dpi=72)
            document.savefig(figure, dpi=160)
            plt.close(figure)


if __name__ == "__main__":
    from matplotlib.backends import backend_pdf

    main()
