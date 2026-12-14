"""Audit the crossed 2× scores and isolate changes in encoder, decoder and their interaction."""

import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from response_controls import BASE, ROOT, TRIALS, digest, directory, read, weights, write_json
from response_plot import INK, PAPER, SUBTLE, heading, plt, save
from response_summary import FEATURES, TRANSFER, estimates, omitted

ENCODERS = (BASE, *TRIALS[1:])
DECODERS = (BASE, *TRIALS)
CONDITIONS = ROOT / "alternate_condition"
FIELDS = ("patch_fid", "fid", "psnr", "low_res_mse", "chroma_ciede2000")


def files(encoder: str, decoder: str) -> tuple[Path, str]:
    if encoder == BASE:
        if decoder == BASE:
            return TRANSFER, BASE
        return ROOT / "steppe" / decoder, f"{BASE}_{decoder}"
    if encoder == decoder:
        return ROOT / "conditioned" / encoder, f"{BASE}_{encoder}_lr"
    return CONDITIONS / encoder / decoder, f"{BASE}_{encoder}_lr_{decoder}"


def reconstruction(encoder: str, decoder: str) -> dict:
    """Read the reconstruction controls, retaining the original per-image order."""
    if encoder == decoder or (encoder == BASE and decoder == TRIALS[0]):
        dest = directory(decoder) / "benchmark"
    elif encoder == BASE:
        dest = ROOT / "old_encoder" / decoder
    else:
        mode = {BASE: "old_decoder", TRIALS[0]: "frozen_decoder"}.get(decoder, f"decoder_{decoder}")
        dest = ROOT / mode / encoder
    row = read(dest / "metrics.json")
    if dest.parent.name in (
        "old_encoder",
        "old_decoder",
        "frozen_decoder",
    ) or dest.parent.name.startswith("decoder_"):
        assert row["settings"]["encoder"] == encoder and row["settings"]["decoder"] == decoder
    images = read(dest / "per_image.json")
    assert images["sample_names"] == [f"{i:04d}" for i in range(1000)]
    original = read(directory(decoder) / "benchmark" / "per_image.json")["psnr"]
    values = np.asarray(images["psnr"])
    assert abs(values.mean() - row["quality"]["psnr"]) < 1e-6
    return dict(**row["quality"], versus_training=estimates(values, np.asarray(original)))


def analyze() -> dict:
    """Validate all 20 cells and compare paired leave-50-out patch FIDs."""
    stats = read(TRANSFER / "metrics.json")["settings"]
    assert (
        stats["minute"] == 120 and stats["steps"] == 30 and stats["seed"] == 0 and not stats["hff"]
    )
    hashes = {name: digest(weights(name)) for name in DECODERS}
    scores = {}
    rows = {}
    entries = []
    for enc in ENCODERS:
        rows[enc] = {}
        if enc != BASE:
            control = CONDITIONS / enc / "manifest.json"
            identity = read(control)
            assert (
                identity["exact"] == 158
                and identity["settings"]
                == read(ROOT / "conditioned" / enc / "metrics.json")["settings"]
            )
            assert len(identity["files"]) == 125
        for dec in DECODERS:
            folder, stem = files(enc, dec)
            record = read(folder / "metrics.json")
            data = record["settings"]
            for key in (
                "weights",
                "vae",
                "suite",
                "minute",
                "steps",
                "shift",
                "temperature",
                "hff",
                "seed",
                "num_samples",
                "sampler",
                "controls",
            ):
                assert data[key] == stats[key], (enc, dec, key)
            assert data["decoder"] == dec and data.get("conditioning_encoder", BASE) == enc
            if enc != BASE and enc != dec:
                assert data["manifest"] == digest(control)
                assert (
                    data["decoder_weights"] == hashes[dec]
                    and data["verification"]["weights"] == hashes[enc]
                )
                assert read(folder / "comparisons.json")["quality"] == record["quality"]
            elif dec != BASE:
                assert data["verification"]["weights"] == hashes[dec]
            scores[enc, dec] = read(FEATURES / f"{stem}_120.json")
            assert scores[enc, dec]["source"] == digest(folder / "patch_features.npy")
            assert abs(scores[enc, dec]["full"] - record["quality"]["patch_fid"]) < 1e-5
            values = {k: record["quality"][k] for k in FIELDS}
            rows[enc][dec] = values
            entries.append(dict(encoder=enc, decoder=dec, **values))
        print(enc, *[f"{dec} {values['patch_fid']:.5f}" for dec, values in rows[enc].items()])
    with (ROOT / "steppe_matrix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    comparisons = {}
    for enc in ENCODERS:
        for dec in DECODERS:
            current = scores[enc, dec]
            comparisons[enc + "_" + dec] = dict(
                changing_encoder=omitted(scores[BASE, dec], current),
                versus_clean=omitted(scores[TRIALS[1], dec], current),
                versus_frozen_decoder=omitted(scores[enc, TRIALS[0]], current),
                versus_pair=omitted(scores[enc, enc], current),
            )
    roundtrips = {enc: {dec: reconstruction(enc, dec) for dec in DECODERS} for enc in ENCODERS}
    for enc, items in roundtrips.items():
        print(
            enc,
            "roundtrip",
            *[f"{dec} {v['patch_fid']:.5f} {v['psnr']:.4f}" for dec, v in items.items()],
        )
    with (ROOT / "reconstruction_matrix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["encoder", "decoder", "patch_fid", "fid", "psnr", "mse", "ciede2000"],
        )
        writer.writeheader()
        for enc, items in roundtrips.items():
            for dec, metrics in items.items():
                values = {k: v for k, v in metrics.items() if k != "versus_training"}
                writer.writerow(dict(encoder=enc, decoder=dec, **values))
    output = dict(settings=stats, quality=rows, comparisons=comparisons, roundtrip=roundtrips)
    write_json(ROOT / "steppe_matrix.json", output)
    return rows


def plot(rows: dict, roundtrip: bool = False) -> None:
    """Color each cell by its change from the original condition under that column's decoder."""
    fig, ax = plt.subplots(figsize=(13.8, 7.92))
    fig.subplots_adjust(left=0.195, right=0.95, top=0.665, bottom=0.228)
    title = "Which part of the VAE improves Steppe 2×?"
    subtitle = "Axis v1 1k   /   512² → 1024²   /   Same 0133 Steppe weights and noise in every cell   /   Lower patch FID is better"
    if roundtrip:
        title = "Which combinations reconstruct best?"
        subtitle = "Axis v1 1k   /   1024² RGB   /   Raw weights and posterior means   /   Lower patch FID is better"
    heading(fig, title, subtitle)
    grid = np.array([[rows[enc][dec]["patch_fid"] for dec in DECODERS] for enc in ENCODERS])
    difference = grid - grid[0]
    ax.imshow(
        -difference, cmap="BuGn", vmin=-0.04, vmax=0.18, aspect="auto", interpolation="nearest"
    )
    ax.set_xticks(
        np.arange(len(DECODERS)),
        labels=(
            "0133  Original",
            "0144  Frozen",
            "0145  Gradual",
            "0146  Gaussian",
            "0147  Four-step",
        ),
    )
    ax.xaxis.tick_top()
    ax.set_yticks(
        np.arange(len(ENCODERS)),
        labels=("0133  Original", "0145  Gradual", "0146  Gaussian", "0147  Four-step"),
    )
    ax.tick_params(colors=INK, length=0, pad=12, labelsize=11.8)
    ax.set_xticks(np.arange(len(DECODERS) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(ENCODERS) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=4)
    ax.tick_params(which="minor", length=0)
    for frame in ax.spines.values():
        frame.set_visible(False)
    fig.text(
        0.055,
        0.719,
        "Encoder  ↓" if roundtrip else "LR encoder  ↓",
        weight="bold",
        color=SUBTLE,
        fontsize=12,
    )
    fig.text(
        0.195,
        0.763,
        "Decoder  →" if roundtrip else "HR decoder  →",
        weight="bold",
        color=SUBTLE,
        fontsize=12,
    )
    for y, enc in enumerate(ENCODERS):
        for x, dec in enumerate(DECODERS):
            value = grid[y, x]
            paired = enc == dec or (enc == BASE and dec == TRIALS[0])
            color = "white" if difference[y, x] < -0.085 else INK
            ax.text(
                x,
                y - 0.093,
                f"{value:.4f}",
                color=color,
                ha="center",
                va="center",
                weight="bold",
                fontsize=15.4,
            )
            ax.text(
                x,
                y + 0.21,
                f"{rows[enc][dec]['psnr']:.3f} dB",
                color=color,
                ha="center",
                va="center",
                fontsize=10.4,
            )
            if paired:
                ax.add_patch(
                    Rectangle(
                        (x - 0.475, y - 0.44), 0.95, 0.88, fill=False, edgecolor="#ef884e", lw=2.7
                    )
                )
    fig.text(
        0.055,
        0.129,
        "Darker green means a larger improvement over the first row in that column. Orange outlines mark the original encoder and decoder pairs.",
        color=INK,
        fontsize=11.2,
    )
    fig.text(
        0.055,
        0.073,
        "16 native 256² patches per image, no HFF. Each row uses one set of encoded photos with five different decoders."
        if roundtrip
        else "Raw 120-minute Steppe, 30 Euler steps, shift 2, seed 0, no HFF. Each row uses one set of predictions with five different decoders.",
        color=SUBTLE,
        fontsize=10.9,
    )
    save(fig, "reconstruction-matrix.png" if roundtrip else "steppe-matrix.png")


if __name__ == "__main__":
    plot(analyze())
    plot(read(ROOT / "steppe_matrix.json")["roundtrip"], True)
