"""Measure the immediate effect of bypassing residual blocks on 4KLSDB before fine-tuning."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stdev.benchmark.run_files import load_run
from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, DEV_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import load_images, model_for

DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "block_removal"


class Bypass(nn.Module):
    """Preserve the identity shortcut for blocks with equal input and output channel counts."""

    def forward(
        self, hidden_states: torch.Tensor, temb: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Unchanged floating-point [B,C,H,W] features without temporal conditioning."""
        assert temb is None
        return hidden_states


def candidates(model: nn.Module) -> list[dict]:
    """Collect individual identity-skip residuals and bottleneck attention."""
    found = []
    total = 0
    for direction, stages in [("enc", model.encoder.down_blocks), ("dec", model.decoder.up_blocks)]:
        for index, stage in enumerate(stages):
            stride = 2 ** (index if direction == "enc" else 3 - index)
            cells = (1024 // stride) ** 2
            for number, layer in enumerate(stage.resnets):
                total += 1
                if layer.conv_shortcut is not None:
                    continue
                count = sum(parameter.numel() for parameter in layer.parameters())
                assert layer.output_scale_factor == 1.0 and layer.time_emb_proj is None
                assert layer.conv1.stride == layer.conv2.stride == (1, 1)
                cost = cells * (layer.conv1.weight.numel() + layer.conv2.weight.numel())
                found.append(
                    dict(
                        key=f"{direction}.{index}.drop{number}",
                        stride=stride,
                        count=count,
                        macs=cost,
                        group=stage.resnets,
                        index=number,
                    )
                )
        middle = (model.encoder if direction == "enc" else model.decoder).mid_block
        attention = middle.attentions[0]
        width = attention.to_q.in_features
        cost = (4 * width**2 + 2 * attention.window**2 * width) * (1024 // 8) ** 2
        found.append(
            dict(
                key=f"{direction}.attention",
                stride=8,
                count=sum(p.numel() for p in attention.parameters()),
                macs=cost,
                group=middle.attentions,
                index=0,
            )
        )
    assert total >= 16
    return found


def quality(output: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """PSNR per crop of clipped, continuous RGB [B,3,S,S] pairs in [0,1]."""
    return (
        -10 * (output.double() - source.double()).square().mean((1, 2, 3)).clamp_min(1e-14).log10()
    )


@torch.inference_mode()
def measure(name: str, count: int, size: int) -> None:
    if name == "init":
        run = load_run(RESEARCH_DIRECTORY / "ar09_vae" / "runs" / "run_0103.py")
        model = (
            sys.modules[type(run).__module__]
            .LocalFlux(True)
            .eval()
            .to(memory_format=torch.channels_last)
        )
    else:
        model = model_for(name, "cpu")
    assert type(model).__name__ == "LocalFlux" and not hasattr(model, "conditioned")
    inputs = load_images("4klsdb", count + 2, size)[1:-1].contiguous(
        memory_format=torch.channels_last
    )

    def encoder(image: torch.Tensor) -> torch.Tensor:
        """CPU float32 RGB [B,3,H,W] in [0,1] to raw means [B,32,H/8,W/8]."""
        return torch.cat([model.posterior(chunk * 2 - 1)[0] for chunk in image.split(2)])

    def decoder(codes: torch.Tensor) -> torch.Tensor:
        """CPU float32 means [B,32,h,w] to clipped RGB [B,3,8h,8w] in [0,1]."""
        return torch.cat([(model.reconstruct(chunk) + 1) * 0.5 for chunk in codes.split(2)]).clamp(
            0, 1
        )

    codes = encoder(inputs)
    reference = decoder(codes)
    original = quality(reference, inputs)
    records = []
    for setup in candidates(model):
        group = setup.pop("group")
        index = setup.pop("index")
        layer = group[index]
        group[index] = Bypass()
        try:
            changed = encoder(inputs) if setup["key"].startswith("enc.") else codes
            output = decoder(changed)
        finally:
            group[index] = layer
        psnr = quality(output, inputs)
        rms = 255 * (reference.double() - output.double()).square().mean((1, 2, 3)).sqrt()
        assert torch.isfinite(psnr).all()
        delta = original - psnr
        row = dict(
            **setup,
            baseline=original.tolist(),
            new=psnr.tolist(),
            drop=float(delta.mean()),
            difference=float(rms.mean()),
            latent_delta=float((codes - changed).square().mean().sqrt()),
            per_100gmac=float(delta.mean()) * 1e11 / setup["macs"],
        )
        records.append(row)
        print(
            name,
            setup["key"],
            "drop",
            round(row["drop"], 3),
            "per 100G",
            round(row["per_100gmac"], 3),
            flush=True,
        )
    torch.testing.assert_close(reference, decoder(encoder(inputs)), atol=1.0e-6, rtol=0.0)
    DESTINATION.mkdir(exist_ok=True, parents=True)
    result = dict(
        name=name, count=count, size=size, records=records, baseline=float(original.mean())
    )
    (DESTINATION / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def plot(names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loaded = [json.loads((DESTINATION / f"{name}.json").read_text()) for name in names]
    assert len({(d["size"], d["count"]) for d in loaded}) == 1
    base = loaded[0]["records"]
    position = np.arange(len(base))
    figure, panels = plt.subplots(
        1,
        3,
        figsize=(17, 10),
        dpi=132,
        facecolor="#f5f8fb",
        gridspec_kw={"width_ratios": [1.25, 1.3, 1.65]},
    )
    figure.subplots_adjust(top=0.78, left=0.12, right=0.962, bottom=0.111, wspace=0.125)
    figure.text(
        0.04,
        0.94,
        "Which parts of the local VAE can we remove?",
        fontsize=23,
        weight="bold",
        color="#132941",
    )
    figure.text(
        0.04,
        0.89,
        f"Bypass one block at a time   /   {loaded[0]['count']} training crops at {loaded[0]['size']}²   /   posterior mean   /   no retraining",
        fontsize=14,
        color="#455b70",
    )
    output = []
    for name, run in zip(names, loaded, strict=True):
        assert [r["key"] for r in run["records"]] == [r["key"] for r in base]
        for r in run["records"]:
            output.append(
                dict(name=name, **{k: v for k, v in r.items() if not isinstance(v, list)})
            )
    colors = ["#2474a1" if r["key"].startswith("enc") else "#088677" for r in base]
    for axis, label in zip(
        panels, ["Parameters (M)", "MACs at 1024² (G)", "PSNR loss on removal (dB)"], strict=True
    ):
        axis.set_ylim(len(base) - 0.5, -0.5)
        axis.set_yticks(position)
        axis.set_yticklabels([])
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e0e9f1")
        axis.tick_params(length=0, pad=6, colors="#233a53", labelsize=11)
        axis.set_title(label, loc="left", pad=14, weight="bold", fontsize=15, color="#132941")
        for spine in axis.spines.values():
            spine.set_visible(False)
    panels[0].set_yticklabels([r["key"].replace(".drop", ".") for r in base])
    panels[0].barh(position, [r["count"] / 1e6 for r in base], color=colors, height=0.62)
    panels[1].barh(position, [r["macs"] / 1e9 for r in base], color=colors, height=0.62)
    for i, run in enumerate(loaded):
        panels[2].scatter(
            [r["drop"] for r in run["records"]],
            position,
            s=66,
            edgecolors="white",
            lw=0.6,
            label="Initial weights" if run["name"] == "init" else run["name"],
        )
    panels[2].axvline(0, color="#7e94a9", lw=1, ls="--")
    handles, labels = panels[2].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.50, 0.851),
        ncol=3,
        frameon=False,
        fontsize=12,
    )
    figure.text(
        0.04,
        0.036,
        "Only blocks with identity shortcuts are eligible. Lower PSNR loss indicates a less disruptive bypass. Training may change this order.",
        fontsize=12,
        color="#455b70",
    )
    dest = DEV_DIRECTORY / "ar09_vae" / "images" / "capacity"
    dest.mkdir(exist_ok=True, parents=True)
    output_path = dest / ("removal-" + "-".join(names))
    figure.savefig(output_path.with_suffix(".png"))
    plt.close(figure)
    with output_path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    print(output_path.with_suffix(".png"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    assert all(n == "init" or (len(n) == 4 and n.isdigit()) for n in args.models)
    if args.plot:
        plot(args.models)
    else:
        for name in args.models:
            measure(name, args.count, args.size)


if __name__ == "__main__":
    main()
