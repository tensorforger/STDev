"""Decode held-out KVAE teacher conversions to check which differences survive the FLUX.2 decoder."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.run_files import load_run
from stdev.paths import DEV_DIRECTORY, REPOSITORY_ROOT, RESEARCH_DIRECTORY

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
sys.path.insert(0, str(Path(__file__).parent))
from calibrate_ar09_teacher import DESTINATION, MEASUREMENTS, restore
from noise import load_images, model_for


def errors(original: torch.Tensor, decoded: torch.Tensor) -> dict[str, list[float]]:
    """Compute RGB PSNR for paired CPU [N,3,256,256] on the [-1,1] scale after clipping the output."""
    assert decoded.shape == original.shape and decoded.isfinite().all()
    residual = ((decoded.clamp(-1, 1) - original) / 2).double()
    result = {}
    for margin in (0, 8):
        region = slice(margin, 256 - margin)
        mse = residual[:, :, region, region].square().mean((1, 2, 3))
        result[f"psnr_{margin}"] = (-10 * mse.log10()).tolist()
    return result


@torch.inference_mode()
def measure() -> None:
    metrics = json.loads(MEASUREMENTS.read_text())
    indices = np.linspace(0, 49690, 162).round().astype(int)[1:-1]
    mask = np.isin(indices, metrics["validation"])
    assert mask.sum() == 32 and indices[mask].tolist() == metrics["validation"]
    assert set(metrics["validation"]).isdisjoint(metrics["fit"])
    pixels = (2 * load_images("4klsdb", 162, 256)[1:-1][mask] - 1).contiguous(
        memory_format=torch.channels_last
    )
    coefficients = torch.load(DESTINATION, map_location="cpu", weights_only=True)
    source = model_for("kvae", "cpu").model.eval().to(memory_format=torch.channels_last)
    flux = model_for("flux2", "cpu").model.eval().to(memory_format=torch.channels_last)
    run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0103.py")
    initial = (
        sys.modules[type(run).__module__]
        .LocalFlux(True)
        .eval()
        .to(memory_format=torch.channels_last)
    )
    codes = torch.cat([source.encode(rgb) for rgb in pixels.split(4)])
    target = torch.cat(
        [flux.quant_conv(flux.encoder(rgb)).chunk(2, dim=1)[0] for rgb in pixels.split(4)]
    )
    original = torch.cat([initial.posterior(rgb)[0] for rgb in pixels.split(4)])
    records = {"kvae_self": errors(pixels, torch.cat([source.decode(z) for z in codes.split(4)]))}
    for name in ("flux2_self", "local_self", *coefficients):
        if name == "flux2_self":
            aligned = target
        elif name == "local_self":
            aligned = original
        else:
            aligned = restore(codes, coefficients[name])
            mse = (aligned.double() - target.double()).square().mean()
            assert abs(float(mse) - metrics["scores"][name]["validation"]["mse"]) < 0.0002
        for decoder in ("flux2", "local"):
            if name in {"flux2_self", "local_self"} and name != decoder + "_self":
                continue
            if decoder == "local":
                decoded = torch.cat([initial.reconstruct(z) for z in aligned.split(4)])
            else:
                decoded = torch.cat(
                    [flux.decoder(flux.post_quant_conv(z)) for z in aligned.split(4)]
                )
            label = name if name.endswith("_self") else f"{name}_{decoder}"
            records[label] = errors(pixels, decoded)
            print(
                label, *(round(float(np.mean(v)), 4) for v in records[label].values()), flush=True
            )
    output = MEASUREMENTS.with_name("kvae_to_flux2_decode.json")
    output.write_text(
        json.dumps(
            dict(validation=metrics["validation"], records=records), indent=2, allow_nan=False
        )
    )
    print(
        "kvae_self",
        *(round(float(np.mean(v)), 4) for v in records["kvae_self"].values()),
        flush=True,
    )


def plot() -> None:
    """Compare latent fit and reconstruction, with paired bootstrap uncertainty for mean PSNR."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(MEASUREMENTS.read_text())
    evaluation = json.loads(MEASUREMENTS.with_name("kvae_to_flux2_decode.json").read_text())
    assert evaluation["validation"] == data["validation"]
    labels = {
        "rotation": "Rotation and scale",
        "covariance": "Covariance matching",
        "linear": "1×1 regression",
        "local": "3×3 regression",
    }
    ink, muted, blue, green = "#122C46", "#4C657C", "#28549B", "#007A69"
    figure = plt.figure(figsize=(15.4, 7.25), dpi=140, facecolor="#F5F8FB")
    figure.text(
        0.043,
        0.914,
        "Mapping KVAE codes into FLUX.2 coordinates",
        color=ink,
        weight="bold",
        fontsize=23,
    )
    figure.text(
        0.043,
        0.845,
        "Fit on 128 paired 4KLSDB crops    /    32 held-out crops at 256²    /    CPU fp32    /    raw posterior means",
        color=muted,
        fontsize=13,
    )
    axes = [
        figure.add_axes((0.186, 0.234, 0.321, 0.467)),
        figure.add_axes((0.602, 0.234, 0.35, 0.467)),
    ]
    rows = evaluation["records"]
    index = np.random.default_rng(907).integers(32, size=(5000, 32))
    y = np.arange(4)[::-1]
    for j, axis in enumerate(axes):
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E0E7EE", linewidth=1)
        axis.set_yticks(y, list(labels.values()) if not j else [""] * len(y))
        axis.tick_params(length=0, labelsize=11, colors=muted, pad=9)
        for spine in axis.spines.values():
            spine.set_color("#D5DFEC")
        axis.set_ylim(-0.6, 3.65)
    left, right = axes
    left.set_title(
        "Variance explained    ↑", loc="left", weight="bold", color=ink, pad=18, fontsize=14
    )
    right.set_title(
        "Decoded RGB PSNR    ↑", loc="left", weight="bold", color=ink, pad=18, fontsize=14
    )
    for shift, color, metric, title in (
        (0.17, blue, "r2", "All codes"),
        (-0.17, green, "detail_r2_1", "Finest spatial band"),
    ):
        values = np.asarray([data["scores"][k]["validation"][metric] for k in labels]) * 100
        bars = left.barh(y + shift, values, height=0.29, color=color, label=title)
        left.bar_label(bars, fmt="%.1f%%", padding=5, fontsize=10, color=ink)
    left.set_xlim(0, 100)
    for offset, color, suffix, label in (
        (0.1, blue, "flux2", "Released decoder"),
        (-0.1, green, "local", "Local decoder at initialization"),
    ):
        values = np.asarray([rows[k + "_" + suffix]["psnr_0"] for k in labels])
        means = values.mean(1)
        lower, upper = np.quantile(values[:, index].mean(-1), [0.025, 0.975], axis=1)
        right.errorbar(
            means,
            y + offset,
            xerr=[means - lower, upper - means],
            color=color,
            capsize=4,
            marker="o",
            ms=6.5,
            linewidth=2,
            linestyle="",
            label=label,
        )
        print(
            suffix,
            "3x3 minus 1x1 dB",
            round(means[-1] - means[-2], 4),
            np.quantile((values[-1] - values[-2])[index].mean(1), [0.025, 0.975]),
        )
    for axis in axes:
        axis.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.116),
            ncols=2,
            fontsize=10,
            labelcolor=ink,
        )
    values = [np.mean(rows[k]["psnr_0"]) for k in ("flux2_self", "local_self", "kvae_self")]
    figure.text(
        0.043,
        0.083,
        f"Own-encoder PSNR    FLUX.2 {values[0]:.2f} dB    /    local FLUX.2 {values[1]:.2f} dB    /    KVAE {values[2]:.2f} dB.   Dots are means with 95% image bootstrap intervals.",
        fontsize=11.4,
        color=ink,
    )
    figure.text(
        0.043,
        0.039,
        "All four conversions take the same released KVAE means. The decoder weights stay fixed throughout. This check is separate from Axis and the DiT evaluation.",
        fontsize=11,
        color=muted,
    )
    output = DEV_DIRECTORY / "ar09_vae" / "images" / "teacher-map.png"
    output.parent.mkdir(exist_ok=True, parents=True)
    figure.savefig(output)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        measure()
    plot()
