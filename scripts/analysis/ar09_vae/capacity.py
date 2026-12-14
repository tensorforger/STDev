"""Measure encoder and decoder allocation against latency, reconstruction and generation."""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from torch.utils.flop_counter import FlopCounterMode

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from results import records

INK = "#162C46"
MUTED = "#49617B"
PAPER = "#F5F8FB"
ENCODER = "#176396"
DECODER = "#008476"


def count(layer: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in layer.parameters())


@torch.inference_mode()
def operations(model: torch.nn.Module) -> tuple[int, int]:
    """Count convolution and matrix-product MACs for one 1024² RGB posterior-mean roundtrip."""
    model.eval()
    with torch.device("meta"):
        pixels = torch.empty(1, 3, 1024, 1024)
        with FlopCounterMode(display=False) as encoder:
            mean = model.posterior(pixels)[0]
        with FlopCounterMode(display=False) as decoder:
            result = model.reconstruct(mean)
        assert mean.shape == (1, 32, 128, 128) and result.shape == pixels.shape
    return encoder.get_total_flops() // 2, decoder.get_total_flops() // 2


def allocation(row: dict) -> dict:
    """Count trainable VAE parameters by stage, including each side's latent projection."""
    name = row["name"]
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / f"run_{name}.py")
    with torch.device("meta"):
        model = run.build()
    if row["architecture"] == "LocalKVAE":
        encoder = count(model.encoder)
        decoder = count(model.decoder)
        down = model.encoder.down
        up = list(reversed(model.decoder.up))
        encoder_middle = model.encoder.mid
        decoder_middle = model.decoder.mid
    else:
        assert row["architecture"] in {"Pyramid", "LocalFlux", "Hybrid"}
        if isinstance(model.encoder, torch.nn.Sequential):
            encoder = count(model.encoder)
            assert len(model.encoder) == 8
            down = [torch.nn.Identity(), model.encoder[:3], model.encoder[3:5], model.encoder[5]]
            encoder_middle = model.encoder[6:]
            assert sum(map(count, down)) + count(encoder_middle) == encoder
        else:
            encoder = count(model.encoder) + count(model.quant_conv)
            down = model.encoder.down_blocks
            encoder_middle = model.encoder.mid_block
        if isinstance(model.decoder, torch.nn.Sequential):
            decoder = count(model.decoder)
            assert len(model.decoder) == 10
            up = [model.decoder[2:4], model.decoder[4:7], model.decoder[7:], torch.nn.Identity()]
            decoder_middle = model.decoder[:2]
            assert sum(map(count, up)) + count(decoder_middle) == decoder
        else:
            decoder = count(model.decoder) + count(model.post_quant_conv)
            up = model.decoder.up_blocks
            decoder_middle = model.decoder.mid_block
    assert encoder + decoder == count(model) == row["parameters"]
    encode_macs, decode_macs = operations(model)
    values = dict(
        name=name,
        architecture=row["architecture"],
        initialization=row["initialization"],
        encoder=encoder,
        decoder=decoder,
        total=encoder + decoder,
        encoder_macs=encode_macs,
        decoder_macs=decode_macs,
        encode=row["encode_latency_ms_mean"],
        decode=row["decode_latency_ms_mean"],
        patch_fid=row["patch_fid"],
        psnr=row["psnr"],
        generation=row.get("dit_fid_5min"),
        steps=row["steps"],
        samples=row["samples"],
        seconds=row["seconds"],
        screened=row["screened"],
        seed=row["seed"],
        crop=row["crop"],
        batch=row["batch"],
    )
    for index, block in enumerate(down):
        values[f"encoder_stride_{2**index}"] = count(block)
    for index, block in enumerate(up):
        values[f"decoder_stride_{8 // 2**index}"] = count(block)
    values["encoder_middle"] = count(encoder_middle)
    values["decoder_middle"] = count(decoder_middle)
    return values


def draw(rows: list[dict], labels: list[str], reference: dict, minutes: int, path: Path) -> None:
    """Plot exact sizes and batch-one times for an explicitly selected set of runs."""
    size = len(rows)
    figure = plt.figure(figsize=(15, 3.4 + size * 0.6), dpi=156, facecolor=PAPER)
    axes = figure.add_axes((0.037, 0.03, 0.926, 0.94))
    axes.set_axis_off()
    axes.set_xlim(0, 100)
    axes.set_ylim(-1.85, size + 3.3)
    axes.text(
        0, size + 2.55, "Where the VAE spends its parameters", fontsize=24, weight="bold", color=INK
    )
    axes.text(
        0,
        size + 1.94,
        f"{minutes} min per VAE     /     Axis v1 1k at 1024²     /     Batch-one latency on RTX 5090     /     Five-minute DiT at 128²",
        fontsize=11.6,
        color=MUTED,
    )
    for x, color, label in ((0, ENCODER, "Encoder"), (11, DECODER, "Decoder")):
        axes.scatter([x + 0.45], [size + 1.23], color=color, marker="s", s=95)
        axes.text(
            x + 1.6, size + 1.23, label, fontsize=11.3, va="center", color=color, weight="bold"
        )
    axes.text(
        31,
        size + 1.23,
        "Segments show the two stages separately. Numbers beside each bar give the sum.",
        color=MUTED,
        fontsize=10.7,
        va="center",
    )
    for x, label, align in (
        (0, "Run", "left"),
        (6, "Configuration", "left"),
        (23, "Parameters, M", "left"),
        (48, "Latency, ms", "left"),
        (78, "Patch ↓", "right"),
        (85, "PSNR ↑", "right"),
        (93, "DiT ↓", "right"),
        (100, "Steps", "right"),
    ):
        axes.text(x, size + 0.39, label, ha=align, color=INK, weight="bold", fontsize=11.5)
    widths = (
        (23, 16, 45, "encoder", "decoder", 1e6),
        (48, 15, 69, "encode", "decode", 1.0),
    )
    best = {
        key: op(row[key] for row in rows if row[key] is not None)
        for key, op in (("patch_fid", min), ("psnr", max), ("generation", min))
        if any(row[key] is not None for row in rows)
    }
    for index, (row, label) in enumerate(zip(rows, labels, strict=True)):
        y = size - 0.47 - index
        if not index % 2:
            axes.axhspan(y - 0.46, y + 0.46, color="white", zorder=-1)
        axes.text(0, y, row["name"], color=INK, fontsize=11.8, va="center", weight="bold")
        axes.text(6, y, label, color=INK, fontsize=10.9, va="center")
        for start, width, end, a, b, denominator in widths:
            scale = width / max(r[a] + r[b] for r in rows)
            position = start
            for key, color in ((a, ENCODER), (b, DECODER)):
                length = row[key] * scale
                axes.barh(y, length, height=0.56, left=position, color=color)
                if length >= 3.65:
                    axes.text(
                        position + length / 2,
                        y,
                        f"{row[key] / denominator:.1f}",
                        color="white",
                        fontsize=9.6,
                        ha="center",
                        va="center",
                    )
                position += length
            axes.text(
                end,
                y,
                f"{(row[a] + row[b]) / denominator:.1f}",
                color=INK,
                fontsize=11.5,
                ha="right",
                va="center",
            )
        for key, x, fmt in (
            ("patch_fid", 78, ".4f"),
            ("psnr", 85, ".2f"),
            ("generation", 93, ".2f"),
            ("steps", 100, ",d"),
        ):
            value = row[key]
            label_value = format(value, fmt) if value is not None else "—"
            leader = key in best and value == best[key]
            axes.text(
                x,
                y,
                label_value,
                color=DECODER if leader else INK,
                fontsize=11.3,
                ha="right",
                va="center",
                weight="bold" if leader else "normal",
            )
    axes.text(
        0,
        -0.63,
        f"FLUX.2 full reference     /     Patch FID {reference['patch_fid']:.4f}     /     PSNR {reference['psnr']:.2f} dB     /     Five-minute DiT FID {reference['dit_fid_5min']:.2f}     /     Encode + decode {reference['encode_latency_ms_mean'] + reference['decode_latency_ms_mean']:.1f} ms",
        fontsize=11.3,
        color=INK,
    )
    axes.text(
        0,
        -1.29,
        "Raw weights and posterior means for roundtrips. DiT uses EMA, 15,136 updates and 3,925 generations with 24 uniform Euler steps, no guidance or HFF.",
        fontsize=10.1,
        color=MUTED,
    )
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "models",
        nargs="*",
        help="Run IDs to plot. The CSV includes all paired conversions and screened WiT pyramids.",
    )
    parser.add_argument("--labels", nargs="+", help="Short per-run descriptions in order.")
    parser.add_argument("--minutes", type=int, default=30)
    args = parser.parse_args()
    measured = records(args.minutes)
    reference = next(row for row in measured if row["name"] == "flux2")
    values = {
        row["name"]: allocation(row)
        for row in measured
        if row.get("architecture") in ("LocalFlux", "LocalKVAE", "Hybrid")
        or (
            row.get("architecture") == "Pyramid"
            and (
                row["screened"]
                or row["name"] in ("0000", "0001", "0002", "0003", "0036", "0043", "0050")
            )
        )
    }
    assert values
    path = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / f"capacity_{args.minutes}min.csv"
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(next(iter(values.values()))))
        writer.writeheader()
        writer.writerows(values.values())
    print(path, len(values), "runs")
    if args.models:
        rows = [values[name] for name in args.models]
        print("Model, GMAC for encode, decode and total at 1024²")
        for row in rows:
            a, b = row["encoder_macs"], row["decoder_macs"]
            print(row["name"], *(round(v / 1e9, 3) for v in (a, b, a + b)))
        labels = args.labels or [""] * len(rows)
        assert len(labels) == len(rows) and all(len(label) <= 19 for label in labels)
        destination = (
            DEV_DIRECTORY / "ar09_vae" / "images" / ("capacity-" + "-".join(args.models) + ".png")
        )
        destination.parent.mkdir(exist_ok=True, parents=True)
        draw(rows, labels, reference, args.minutes, destination)
        print(destination)


if __name__ == "__main__":
    main()
