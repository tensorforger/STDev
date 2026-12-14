"""Audit all subpixel phases on a common set of smooth segments and show unchanged DiT draws."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from stdev.paths import DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from decoder_chart import count_steps
from decoder_pilot import measure
from late_evaluation import FOLDER, checkpoint
from late_phase import BASE, DESTINATION, write_json
from noise import decode
from texture import header

TAGS = (
    BASE,
    "raw_0_0",
    "raw_10_0",
    "weak_0_0",
    "weak_10_0",
    "weak_0_0_texture",
    "weak_10_0_texture",
)
LABELS = (
    "Original 0131",
    "0.10",
    "0.10 + peaks",
    "0.02",
    "0.02 + peaks",
    "0.02 + texture",
    "0.02 + both",
)
PLOTS = DEV_DIRECTORY / "ar09_vae" / "images"
CODES = DEV_DIRECTORY / "ar09_vae" / "decoder_pilot" / "comparison"
SOURCE = FOLDER / "frozen_steps.json"


@torch.inference_mode()
def extract(tag: str) -> None:
    start = time.monotonic()
    data = torch.load(DESTINATION / f"{BASE}.pt", weights_only=True, map_location="cpu", mmap=True)
    model, digest = checkpoint(tag)
    model.to(memory_format=torch.channels_last)
    z = data["generated"]
    assert z.shape == (640, 32, 16, 16)
    estimates = torch.cat([decode(model, t) for t in z.split(8)])
    rgb = estimates.permute(0, 2, 3, 1).mul(255).round().byte().numpy()
    result = measure(rgb)
    if tag != BASE:
        prior = json.loads((FOLDER / f"{tag}.json").read_text())
        assert prior["denoiser"] == data["denoiser"]
        assert abs(prior["points"][-1]["frozen_jumps"]["excess"] - result["excess"]) < 0.00005
    CODES.mkdir(exist_ok=True, parents=True)
    np.save(CODES / f"{tag}.npy", rgb)
    write_json(CODES / f"{tag}.json", dict(source=data["denoiser"], checkpoint=digest, data=result))
    print(
        tag,
        "seconds",
        round(time.monotonic() - start),
        "excess",
        round(result["excess"] * 100, 4),
        flush=True,
    )


def read(tag: str) -> torch.Tensor:
    """Read the fixed 640 frozen DiT samples as uint8 [640,128,128,3] RGB."""
    data = np.load(CODES / f"{tag}.npy")
    assert data.shape == (640, 128, 128, 3) and data.dtype == np.uint8
    return torch.from_numpy(data)


def overall(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Get pooled event rates per phase and by-photo influence of the pooled rate, in percentage points."""
    total = counts.sum(0)
    rates = total[:, 1] / total[:, 0]
    population = total[:, 1].sum() / total[:, 0].sum()
    terms = (counts[:, :, 1].sum(1) - population * counts[:, :, 0].sum(1)) / counts[:, :, 0].sum(
        1
    ).mean()
    return 100 * np.r_[rates, population], 100 * terms


def statistics() -> dict:
    reference = read(BASE)
    results = {}
    signatures = set()
    effects = {}
    for tag in TAGS:
        record = json.loads((CODES / f"{tag}.json").read_text())
        signatures.add(record["source"])
        counts = count_steps(reference, read(tag))
        if not results:
            selected = counts[:, :, 0]
            values = counts[:, 0, 1] - counts[:, 4, 1]
            order = np.argsort(values, kind="stable")
            picks = [int(order[i]) for i in [320, 576, 627]]
            large = counts[:, 0, 0].sum()
            assert large == record["data"]["flat_candidates"]
        np.testing.assert_array_equal(selected, counts[:, :, 0])
        rates, influence = overall(counts)
        total = counts.sum(0)
        effects[tag] = influence
        results[tag] = dict(
            rates=rates.tolist(),
            jump=float(rates[0] - rates[4]),
            large=float(100 * total[0, 2] / total[0, 0]),
        )
        if tag == BASE:
            assert abs(float(rates[0] - rates[4]) - 100 * record["data"]["excess"]) < 1e-6
    assert len(signatures) == 1
    for j in (2, 4, 6):
        normal, peaks = TAGS[j - 1 : j + 1]
        delta = effects[peaks] - effects[normal]
        results[peaks].update(
            delta=results[peaks]["rates"][-1] - results[normal]["rates"][-1],
            error=float(delta.std(ddof=1) / np.sqrt(len(delta))),
        )
    result = dict(selected=picks, cases=results)
    write_json(SOURCE, result)
    return result


def sheet(result: dict, alternative: bool = False) -> None:
    picks = result["selected"]
    selected = [(TAGS[i], LABELS[i]) for i in (0, 1, 2, 3, 4, 6)]
    caption = "Fixed 0131 codes   /   128 px images shown at 2×   /   Labels give teacher weight   /   Both = peaks penalty and stronger texture loss"
    if alternative:
        selected = [
            (BASE, "Original 0131"),
            ("weak_0_0", "Joint control"),
            ("weak_10_0", "Joint peaks"),
            ("weak_10_0_relative", "Joint relative"),
            ("decoder_0_0", "Frozen control"),
            ("decoder_10_0_relative", "Frozen relative"),
        ]
        caption = "0131 DiT codes   /   128 px at 2×   /   Joint updates both halves with teacher 0.02   /   Frozen updates the decoder only   /   Gram 0.6"
    scale = 2
    left, top = 145, 156
    width, height = left + 268 * len(selected), top + 300 * len(picks) + 62
    image = Image.new("RGB", (width, height), "#122539")
    draw = ImageDraw.Draw(image)
    header(draw, 23, 36, "Same DiT samples through six decoders", 29, True)
    header(
        draw,
        23,
        79,
        caption,
        19,
    )
    originals = []
    for i, (tag, label) in enumerate(selected):
        x = left + 268 * i
        header(draw, x + 128, 122, label, 19, True, "mm")
        batch = read(tag)[picks]
        counts = count_steps(read(BASE)[picks], batch)
        for j, index in enumerate(picks):
            y = top + j * 300
            if i == 0:
                header(draw, 17, y + 113, f"Draw {index}", 18, True)
                header(draw, 17, y + 139, ["Median", "90th pct.", "98th pct."][j], 16)
            tile = Image.fromarray(batch[j].numpy()).resize(
                (128 * scale, 128 * scale), Image.Resampling.NEAREST
            )
            image.paste(tile, (x, y))
            originals.append((x, y, batch[j].numpy()))
            n = int(counts[j, 0, 1])
            flat = int(counts[j, 0, 0])
            header(draw, x + 128, y + 275, f"{n} / {flat} segments", 16, False, "mm")
    header(
        draw,
        22,
        height - 43,
        "Counts use the original decoder’s smooth eight-pixel boundaries. Rows are ranked by its excess count over midpoints, before inspecting any tuned output.",
        17,
    )
    path = PLOTS / ("relative-steps-0131.png" if alternative else "late-steps-0131.png")
    image.save(path)
    with Image.open(path) as check:
        for x, y, pixels in originals:
            np.testing.assert_array_equal(
                np.array(check.crop((x, y, x + 256, y + 256)))[::2, ::2], pixels
            )
    print(path, len(originals), "tiles verified")


def profile(result: dict, alternative: bool = False) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.25), sharey=True)
    fig.subplots_adjust(left=0.076, right=0.973, top=0.75, bottom=0.292, wspace=0.10)
    fig.text(
        0.028,
        0.924,
        "Does training move the extra color steps to another pixel?",
        fontsize=18,
        weight="bold",
        color="#112839",
    )
    fig.text(
        0.028,
        0.85,
        "640 fixed DiT samples   /   All decoders measured at the same smooth sites   /   Four byte levels or more across each 8-pixel line",
        fontsize=11,
        color="#495e6c",
    )
    for i, ax in enumerate(axes):
        titles = ["Teacher 0.10", "Teacher 0.02", "Teacher 0.02, stronger texture"]
        series = [TAGS[n] for n in (0, 2 * i + 1, 2 * i + 2)]
        if alternative:
            titles = [
                "Joint, coefficient 8.78",
                "Joint, coefficient 17.56",
                "Frozen encoder, coefficient 17.56",
            ]
            series = [
                BASE,
                *[
                    ("weak_0_0", "weak_5_0_relative"),
                    ("weak_0_0", "weak_10_0_relative"),
                    ("decoder_0_0", "decoder_10_0_relative"),
                ][i],
            ]
        case = result["cases"][series[-1]]
        ax.set_title(
            titles[i],
            fontsize=12,
            weight="bold",
            loc="left",
            pad=11,
        )
        for k, color, title in zip(
            series,
            ("#93a1a8", "#345e94", "#127568"),
            (
                "Original 0131",
                "Ordinary continuation",
                "With relative penalty" if alternative else "With peaks penalty",
            ),
            strict=True,
        ):
            values = result["cases"][k]["rates"]
            ax.plot(
                range(9),
                values[:8] + values[:1],
                c=color,
                ls="--" if k == BASE else "-",
                marker=".",
                label=title,
                linewidth=2.2,
            )
        ax.set_xlim(-0.15, 8.15)
        ax.set_xticks(range(9))
        ax.set_xlabel(f"Overall change {case['delta']:+.2f} ± {case['error']:.2f} pp", labelpad=12)
        ax.grid(axis="y", c="#d7e2e9")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    axes[0].set_ylabel("Segments with a color step (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, ncol=3, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.02)
    )
    fig.text(
        0.5,
        0.126,
        "Pixel offset within one period. Positions 0 and 8 repeat the same boundary. Changes compare each pair of continuations, with one paired SE.",
        ha="center",
        fontsize=9,
        color="#495e6c",
    )
    path = PLOTS / ("relative-positions-0131.png" if alternative else "late-positions-0131.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--relative", action="store_true")
    args = parser.parse_args()
    assert not torch.cuda.is_available()
    if args.relative:
        result = json.loads(SOURCE.read_text())
        rows = json.loads((FOLDER / "phase-choices-0131-frozen.json").read_text())["trials"]
        for tag, item in rows.items():
            result["cases"][tag] = dict(
                rates=item["phases"], delta=item["delta_pooled"][0], error=item["delta_pooled"][1]
            )
        profile(result, True)
        sheet(result, True)
    elif args.report_only or args.plot_only:
        result = json.loads(SOURCE.read_text()) if args.plot_only else statistics()
        for tag, case in result["cases"].items():
            print(tag, *np.round(case["rates"], 3), round(case["jump"], 3), round(case["large"], 3))
        profile(result)
        sheet(result)
    else:
        assert args.names
        for tag in args.names:
            assert tag == BASE or (
                tag.startswith(("weak_", "raw_", "decoder_")) and Path(tag).name == tag
            )
            extract(tag)


if __name__ == "__main__":
    main()
