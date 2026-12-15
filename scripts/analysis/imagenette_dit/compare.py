"""Verify matched Imagenette runs and show the first draw of each class across decoders."""

import json
import sys

import matplotlib.pyplot as pyplot
import torch
from safetensors.torch import load_file

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
from imagenette_dit import CACHE, OUTPUT, SHARED, UPDATES, VAES
from imagenette_dit_eval import decode
from imagenette_linear_probe import OUTPUT as PROBES

CLASSES = (
    "Tench",
    "Springer",
    "Cassette",
    "Chain saw",
    "Church",
    "French horn",
    "Garbage truck",
    "Gas pump",
    "Golf ball",
    "Parachute",
)


def verify(rows: list[dict]) -> None:
    """Check training budgets, initial states, labels, sample counts and class scores."""
    assert sorted(row["name"] for row in rows) == sorted(VAES)
    validation = torch.tensor(
        json.loads((CACHE / "manifest.json").read_text())["splits"]["val"]["labels"]
    )
    order = torch.randperm(len(validation), generator=torch.Generator().manual_seed(710))
    centers = load_file(CACHE / "inception.safetensors")["centers"]
    signatures = {}
    for row in rows:
        name = row["name"]
        source = OUTPUT / SHARED.get(name, name)
        training = json.loads((source / "train.json").read_text())
        assert training["updates"] == UPDATES and training["batch"] == 64
        for key in ("draws", "shared", "initial"):
            group = training["channels"] if key == "initial" else key
            assert signatures.setdefault(group, training[key]) == training[key]
        for tag, labels in (("generation", validation[order]), ("roundtrip", validation)):
            features = load_file(OUTPUT / name / f"{tag}_features.safetensors")
            assert torch.equal(features["labels"], labels)
            assert row[tag]["samples"] == len(labels) == len(features["features"])
            predicted = (features["features"] @ centers.T).argmax(1)
            assert abs(float(predicted.eq(labels).float().mean()) - row[tag]["accuracy"]) < 1e-6


@torch.inference_mode()
def sheet(rows: list[dict]) -> None:
    """Show one matched generation per class for each decoder in order of generation FID."""
    figure, axes = pyplot.subplots(len(rows), 10, figsize=(16, 20.8))
    figure.subplots_adjust(left=0.17, right=0.99, top=0.945, bottom=0.01, wspace=0.035, hspace=0.05)
    figure.text(
        0.01, 0.977, "Imagenette  •  First generation per class", fontsize=19, weight="bold"
    )
    figure.text(
        0.01,
        0.96,
        "30,720 updates    /    EMA    /    24 Euler steps    /    3,925 samples per row    /    Lower FID is better",
        fontsize=12,
    )
    for row, plots in zip(rows, axes, strict=True):
        name = row["name"]
        samples = load_file(OUTPUT / row["encoder"] / "generated.safetensors")
        indices = [int(torch.where(samples["labels"] == i)[0][0]) for i in range(10)]
        pixels = (
            decode(name, VAES[name].load().eval(), samples["latents"][indices].cuda())
            .cpu()
            .clamp(0, 1)
        )
        for axis, image in zip(plots, pixels, strict=True):
            axis.imshow(image.permute(1, 2, 0))
            axis.set_axis_off()
        plots[0].text(
            -0.1,
            0.58,
            VAES[name].label,
            ha="right",
            va="center",
            transform=plots[0].transAxes,
            fontsize=11,
            weight="bold",
        )
        plots[0].text(
            -0.1,
            0.38,
            f"FID {row['generation']['fid']:.2f}",
            ha="right",
            va="center",
            transform=plots[0].transAxes,
            fontsize=11,
        )
    for axis, label in zip(axes[0], CLASSES, strict=True):
        axis.set_title(label, fontsize=11)
    figure.savefig(OUTPUT / "comparison.png", dpi=155)
    pyplot.close(figure)


def main() -> None:
    torch.set_num_threads(4)
    rows = json.loads((OUTPUT / "results.json").read_text())["results"]
    verify(rows)
    probes = json.loads((PROBES / "grid16" / "results.json").read_text())["results"]
    table = [
        "| VAE | Token width | FID ↓ | KID × 1,000 ↓ | Class % ↑ | Roundtrip FID ↓ | Mean probe % ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        name = row["name"]
        probe = next(entry for entry in probes if entry["name"] == name)
        generation = row["generation"]
        table.append(
            f"| {VAES[name].label} | {probe['shape'][0]} | {generation['fid']:.2f} | "
            f"{generation['kid'] * 1000:.2f} | {generation['accuracy'] * 100:.2f} | "
            f"{row['roundtrip']['fid']:.2f} | {probe['mean']['accuracy'] * 100:.2f} |"
        )
    (OUTPUT / "summary.md").write_text("\n".join(table) + "\n")
    sheet(rows)


if __name__ == "__main__":
    main()
