"""Separate changes caused by image context from directly matching a teacher's latent channels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import model_for

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "teacher_context"
INDICES = np.linspace(0, 49690, 162).round().astype(int)[1:-1][2::10]
assert len(INDICES) == 16
assert not set(INDICES).intersection((24680, 26573, 28922, 33187, 34421, 42983, 49510))


def training_images() -> torch.Tensor:
    """The same 16 held-out 4KLSDB RGB [16,3,1024,1024] crops on [-1,1] in CPU fp32."""
    shards = [
        np.load(path, mmap_mode="r")
        for path in sorted((TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k").glob("*.npy"))
    ]
    rgb = np.stack([shards[index // 629][index % 629] for index in INDICES])
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(255).mul(2).sub(1)


def center(batch: torch.Tensor, size: int) -> torch.Tensor:
    """Center crop a square [N,C,H,H] batch to [N,C,size,size] without resizing."""
    start = (batch.shape[-1] - size) // 2
    assert start >= 0 and 2 * start + size == batch.shape[-1] == batch.shape[-2]
    return batch[:, :, start : start + size, start : start + size].contiguous(
        memory_format=torch.channels_last
    )


@torch.inference_mode()
def measure(name: str, wide: bool) -> None:
    folder = OUTPUT / name
    folder.mkdir(exist_ok=True, parents=True)
    pixels = training_images()
    model = model_for(name, "cpu")
    if name in ("flux2", "kvae"):
        model = model.model
        del model.decoder
    model.eval().to(memory_format=torch.channels_last)
    for size in (256, 512, 1024) if wide else (256,):
        path = folder / f"{size}.pt"
        if path.exists():
            continue
        means = []
        for batch in center(pixels, size).split(1 if size == 1024 else 4):
            if name in ("flux2", "kvae"):
                raw = model.encoder(batch)
                if name == "flux2":
                    raw = model.quant_conv(raw)
                values = raw.chunk(2, dim=1)[0]
            else:
                values = model.posterior(batch)[0]
            means.append(center(values, 32).clone())
        codes = torch.cat(means).contiguous()
        assert codes.shape == (len(INDICES), 32, 32, 32) and codes.isfinite().all()
        temporary = path.with_suffix(".tmp")
        torch.save(dict(indices=INDICES.tolist(), means=codes), temporary)
        temporary.replace(path)
        print(name, size, float(codes.square().mean().sqrt()), flush=True)


def load(name: str, size: int) -> torch.Tensor:
    """Load [16,32,32,32] raw means sampled over the central 256 pixels of each scene."""
    record = torch.load(OUTPUT / name / f"{size}.pt", map_location="cpu", weights_only=True)
    assert record["indices"] == INDICES.tolist()
    return record["means"].double()


def compare(observed: torch.Tensor, expected: torch.Tensor) -> dict:
    """Compare corresponding raw means [16,32,S,S] without a linear fit or a change of basis."""
    error = observed - expected
    coarse = functional.avg_pool2d(error, 2)
    target_coarse = functional.avg_pool2d(expected, 2)
    variance = expected.var(dim=(0, 2, 3), correction=0).mean()
    mean_square = error.square().mean()
    low = coarse.square().mean()
    total_power = expected.square().mean()
    coarse_power = target_coarse.square().mean()
    return dict(
        mse=float(mean_square),
        maximum=float(error.abs().max()),
        relative_rms=float((mean_square / variance).sqrt()),
        mean_fraction=float(error.mean((2, 3)).square().mean() / mean_square.clamp_min(1e-20)),
        coarse_mse=float(low),
        detail_mse=float(mean_square - low),
        coarse_ratio=float(low / coarse_power),
        detail_ratio=float((mean_square - low) / (total_power - coarse_power)),
        per_image=error.square().mean((1, 2, 3)).tolist(),
    )


def summarize(names: list[str], teacher: str | None) -> None:
    header = "source target side mse relative_rms mean_fraction coarse_ratio detail_ratio max"
    print(header)
    for name in names:
        if teacher:
            pairs = [(name, 256, teacher, 256, 32)]
        else:
            pairs = [
                (name, small, name, large, 16)
                for small, large in [(256, 512), (256, 1024), (512, 1024)]
            ]
        for a, b, c, d, size in pairs:
            metrics = compare(center(load(a, b), size), center(load(c, d), size))
            result = dict(
                source=a,
                source_crop=b,
                target=c,
                target_crop=d,
                side=size,
                indices=INDICES.tolist(),
                scores=metrics,
            )
            (OUTPUT / a / f"{b}_{c}_{d}_{size}.json").write_text(
                json.dumps(result, indent=2, allow_nan=False)
            )
            print(
                f"{a}/{b}",
                f"{c}/{d}",
                size,
                *(
                    round(metrics[k], 6)
                    for k in (
                        "mse",
                        "relative_rms",
                        "mean_fraction",
                        "coarse_ratio",
                        "detail_ratio",
                        "maximum",
                    )
                ),
            )


def plot(names: list[str]) -> None:
    """Plot aggregate context sensitivity and a median example from the two released encoders."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from stdev.paths import DEV_DIRECTORY

    assert names[:2] == ["flux2", "kvae"] and len(names) == 5
    titles = {
        "flux2": "FLUX.2 full",
        "kvae": "KVAE 3.0",
        "0106": "0106 · local FLUX.2",
        "0089": "0089 · local KVAE",
        "0113": "0113 · WiT",
    }
    ink, muted, teal, blue = "#152D47", "#4B657B", "#00816E", "#30599C"
    series = []
    for name in names:
        full = center(load(name, 1024), 16)
        scale = full.var(dim=(0, 2, 3), correction=0).mean().sqrt()
        series.append(
            [
                (center(load(name, size), 16) - full).square().mean(1).sqrt().numpy()
                * 100
                / scale.item()
                for size in (256, 512)
            ]
        )
    data = np.array(series)
    values = np.sqrt((data**2).mean((2, 3, 4)))
    within = np.sqrt((data[:2, 1] ** 2).mean((0, 2, 3)))
    index = int(np.argmin(np.abs(within - np.median(within))))
    pixels = training_images()[index].permute(1, 2, 0).numpy() * 0.5 + 0.5
    figure = plt.figure(figsize=(16, 9.25), dpi=142, facecolor="#F5F8FB")
    figure.text(
        0.048,
        0.925,
        "How much does distant context change a latent code?",
        fontsize=23,
        weight="bold",
        color=ink,
    )
    figure.text(
        0.048,
        0.873,
        "16 training photos from 4KLSDB    /    CPU float32    /    raw posterior means in the central 128 × 128 pixels    /    no resizing",
        fontsize=12,
        color=muted,
    )
    source = figure.add_axes((0.048, 0.449, 0.201, 0.35))
    source.imshow(pixels)
    for side, color in ((512, "#42E8DA"), (256, "#ABC3FF"), (128, "white")):
        offset = 512 - side / 2
        for line, width in (("#102030", 4), (color, 2.4)):
            source.add_patch(
                Rectangle((offset, offset), side, side, edgecolor=line, linewidth=width, fill=False)
            )
    source.set_axis_off()
    source.set_title(
        "Nested input crops", loc="left", color=ink, weight="bold", fontsize=13.5, pad=11
    )
    figure.text(
        0.048, 0.414, f"Example    /    4KLSDB row {INDICES[index]:,}", fontsize=10, color=muted
    )
    figure.text(0.048, 0.377, "White marks the region measured.", fontsize=10, color=muted)
    positions = [0.438, 0.721]
    for j, left in enumerate(positions):
        axis = figure.add_axes((left, 0.448, 0.219, 0.345))
        y = np.arange(len(names))
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E1E9F0")
        axis.set_xlim(0, 39)
        axis.set_ylim(-0.5, len(names) - 0.5)
        axis.set_xticks([0, 10, 20, 30])
        axis.set_yticks(
            y, [titles.get(name, name) for name in names] if j == 0 else ["" for _ in names]
        )
        axis.tick_params(labelsize=11, colors=muted, length=0, pad=6)
        axis.invert_yaxis()
        for spine in axis.spines.values():
            spine.set_color("#E0E7EE")
        axis.set_title(
            f"{256 if j == 0 else 512} vs 1024 px input",
            loc="left",
            weight="bold",
            color=ink,
            pad=12,
            fontsize=13.5,
        )
        for k, rms in enumerate(values[:, j]):
            color = blue if j == 0 else teal
            axis.barh(k, rms, height=0.45, color=color)
            axis.text(
                rms + 0.75,
                k,
                f"{rms:.2f}%" if rms >= 0.01 else "<0.01%",
                va="center",
                fontsize=10.6,
                color=ink,
            )
        axis.set_xlabel("Relative RMS change", color=muted, fontsize=11, labelpad=7)
    for i, name in enumerate(names):
        axis = figure.add_axes((0.048 + i * 0.161, 0.106, 0.114, 0.198))
        gradient = axis.imshow(
            data[i, 1, index], interpolation="nearest", vmin=0, vmax=40, cmap="magma"
        )
        axis.set_axis_off()
        axis.set_title(
            titles.get(name, name), loc="left", fontsize=10.5, weight="bold", color=ink, pad=8
        )
    figure.text(0.856, 0.266, "512 vs 1024 px", fontsize=11, color=ink, weight="bold")
    figure.text(0.856, 0.227, "Example region", fontsize=10, color=muted)
    axis = figure.add_axes((0.857, 0.165, 0.086, 0.023))
    bar = figure.colorbar(gradient, cax=axis, orientation="horizontal", ticks=[0, 20, 40])
    bar.ax.tick_params(length=0, colors=muted, labelsize=9.6)
    bar.ax.set_xticklabels(["0", "20%", "40%+"])
    bar.outline.set_visible(False)
    figure.text(
        0.048,
        0.046,
        "Values use each encoder’s own RMS channel deviation at 1024 px. Bars pool all 16 photos. The example is nearest the median change of the two released encoders.",
        color=muted,
        fontsize=10.6,
    )
    destination = DEV_DIRECTORY / "ar09_vae" / "images" / "teacher-context.png"
    destination.parent.mkdir(exist_ok=True, parents=True)
    figure.savefig(destination)
    plt.close(figure)
    print(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--wide", action="store_true", help="Include 512 and 1024 crops.")
    parser.add_argument("--teacher", choices=("flux2", "kvae"))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.plot:
        plot(args.models)
        return
    if not args.report_only:
        for name in args.models:
            measure(name, args.wide)
    if args.wide or args.teacher or args.report_only:
        summarize(args.models, args.teacher)


if __name__ == "__main__":
    main()
