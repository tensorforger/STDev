"""Measure bounded roundtrip sensitivity on prespecified, evenly spaced Axis crops."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.paths import BENCHMARK_CACHE_DIRECTORY, DEV_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from noise import decode, encode
from worst_case import (
    BASE,
    LABELS,
    MODELS,
    SEED,
    as_bytes,
    load,
    optimize,
    quantize,
    read_image,
    store_image,
    validate,
)
from worst_transfer import errors, permute_pixels

BUDGETS = (2, 8)


def cases(count: int, size: int) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Fixed clean and noisy float32 [3,S,S] center crops in [0,1] and integer step limits."""
    cache = np.load(BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r")
    assert len(cache) == 1000 and cache.shape[1:3] == (1024, 1024)
    indices = ((np.arange(count) + 0.5) * len(cache) / count).astype(int)
    start = (1024 - size) // 2
    region = slice(start, start + size)
    examples, bounds = {}, {}
    for index in indices:
        rgb = torch.from_numpy(cache[index, region, region].copy()).permute(2, 0, 1).float() / 255
        generator = torch.Generator().manual_seed(SEED + int(index))
        noise = torch.rand(rgb.shape, generator=generator) * 2 - 1
        for limit in BUDGETS:
            key = f"{index:04d}_{limit}"
            examples["clean_" + key] = rgb
            examples[key] = quantize((rgb + noise * (limit / 255)).clamp(0, 1))
            bounds[key] = limit
    return examples, bounds


def search(directory: Path, name: str, args: argparse.Namespace) -> None:
    model = load(name, args.device)
    start = time.monotonic()
    inputs, budgets = cases(args.count, args.size)
    keys = tuple(budgets)
    validate(model, inputs[keys[0]][None].to(args.device, memory_format=torch.channels_last))
    records = {}
    folder = directory / name
    folder.mkdir(exist_ok=True, parents=True)
    for position in range(0, len(keys), args.batch):
        group = keys[position : position + args.batch]
        pictures, summary = optimize(model, inputs, group, args.steps, budgets)
        for key in group:
            photo, output = pictures[key]
            store_image(folder / f"{key}.png", photo)
            store_image(folder / f"{key}_output.png", output)
        records.update(summary)
    elapsed = time.monotonic() - start
    row = dict(
        name=name,
        seed=SEED,
        count=args.count,
        steps=args.steps,
        size=args.size,
        device=args.device,
        seconds=elapsed,
        batch=args.batch,
        searches=records,
        bounds=budgets,
    )
    (folder / "search.json").write_text(json.dumps(row, indent=2, allow_nan=False))
    print(name, "complete", len(records), "seconds", round(elapsed, 2), flush=True)


@torch.inference_mode()
def replay(directory: Path, name: str, batch: int) -> None:
    folder = directory / name
    record = json.loads((folder / "search.json").read_text())
    inputs, bounds = cases(record["count"], record["size"])
    assert record["bounds"] == bounds and record["seed"] == SEED and record["name"] == name
    model = load(name, "cpu")
    scores = []
    for key, limit in bounds.items():
        index = key.split("_")[0]
        clean = as_bytes(inputs["clean_" + key])
        optimized = read_image(folder / f"{key}.png")
        expected_output = read_image(folder / f"{key}_output.png")
        expected_mse = errors(optimized, expected_output)["mse"]
        result = record["searches"][key]
        assert abs(expected_mse - result["mse"]) < 1e-10
        assert abs(expected_mse - max(result["trace"])) < 2e-7
        assert len(result["trace"]) == record["steps"] + 1
        shuffled = permute_pixels(optimized, clean, SEED + int(index) + 1024, limit)
        candidates = {
            "clean": clean,
            "initial": as_bytes(inputs[key]),
            "shuffled": shuffled,
            "optimized": optimized,
        }
        x = (
            torch.stack(list(candidates.values()))
            .float()
            .contiguous(memory_format=torch.channels_last)
            / 255
        )
        predictions = torch.cat(
            [as_bytes(decode(model, encode(model, part))) for part in x.split(batch)]
        )
        row = dict(
            model=name,
            index=index,
            limit=limit,
            steps=record["steps"],
            size=record["size"],
            best_step=result["step"],
        )
        for (case, input_bytes), output in zip(candidates.items(), predictions, strict=True):
            assert (input_bytes.short() - clean.short()).abs().max() <= limit
            score = errors(input_bytes, output)
            row[case + "_mse"] = score["mse"]
            row[case + "_psnr"] = score["psnr"]
            row[case + "_source_psnr"] = errors(clean, output)["psnr"]
            row[case + "_input_rms"] = errors(clean, input_bytes)["rms"]
            row[case + "_output_rms"] = errors(predictions[0], output)["rms"]
            store_image(folder / f"{key}_{case}_cpu.png", output)
        assert abs(row["shuffled_input_rms"] - row["optimized_input_rms"]) < 1e-10
        row["replay_delta"] = row["optimized_mse"] - expected_mse
        row["psnr_gap"] = row["shuffled_psnr"] - row["optimized_psnr"]
        scores.append(row)
    data = dict(scores=scores, count=record["count"], size=record["size"], steps=record["steps"])
    (folder / "replay.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print(
        name,
        "validated",
        len(scores),
        "largest MSE change",
        max(abs(r["replay_delta"]) for r in scores),
        flush=True,
    )


def report(directory: Path, names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = DEV_DIRECTORY / "ar09_vae" / "images" / "worst-case" / directory.name
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    expected = None
    for name in names:
        results = json.loads((directory / name / "replay.json").read_text())
        audit = [(r["index"], r["limit"], r["steps"], r["size"]) for r in results["scores"]]
        if expected is None:
            expected = audit
        assert expected == audit and len(expected) == len(BUDGETS) * results["count"]
        rows.extend(results["scores"])
    with (destination / "photos.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Maximum independent replay drift", max(abs(r["replay_delta"]) for r in rows))
    figure, panels = plt.subplots(
        2, 2, figsize=(16, max(9.5, len(names) + 1.2)), dpi=130, facecolor="#f5f8fb"
    )
    figure.subplots_adjust(top=0.82, bottom=0.115, left=0.103, right=0.96, hspace=0.32, wspace=0.26)
    figure.text(
        0.044,
        0.939,
        "Small changes to ordinary photographs",
        fontsize=23,
        weight="bold",
        color="#132941",
    )
    figure.text(
        0.044,
        0.896,
        f"Axis v1   /   {results['count']} evenly spaced {results['size']}² center crops   /   {results['steps']} projected steps   /   the same images for every VAE",
        fontsize=14,
        color="#455b70",
    )
    print(
        "limit model mean clean / shuffled / optimized PSNR, input and output RMS, shuffled output RMS, mean and median gap, number worse"
    )
    for col, limit in enumerate(BUDGETS):
        axes = panels[:, col]
        axes[0].set_title(
            f"Roundtrip PSNR (dB)   /   ±{limit} levels",
            loc="left",
            fontsize=14,
            weight="bold",
            pad=10,
        )
        axes[1].set_title(
            f"Change in decoded RGB (RMS)   /   ±{limit} levels",
            loc="left",
            fontsize=14,
            weight="bold",
            pad=10,
        )
        for i, name in enumerate(names):
            local = [r for r in rows if r["model"] == name and r["limit"] == limit]
            assert len(local) == results["count"]

            def values(field: str) -> np.ndarray:
                return np.array([r[field] for r in local])

            fields = [
                "clean_psnr",
                "shuffled_psnr",
                "optimized_psnr",
                "optimized_input_rms",
                "optimized_output_rms",
                "shuffled_output_rms",
                "psnr_gap",
            ]
            print(
                limit,
                name,
                *(round(float(values(key).mean()), 3) for key in fields),
                round(float(np.median(values("psnr_gap"))), 3),
                int((values("psnr_gap") > 0).sum()),
            )
            for j, suffix in enumerate(["_psnr", "_output_rms"]):
                labels = ["clean", "shuffled", "optimized"] if j == 0 else ["shuffled", "optimized"]
                colors = {"clean": "#1b746b", "shuffled": "#7695b0", "optimized": "#bd2951"}
                plotted = [values(label + suffix).mean() for label in labels]
                axes[j].hlines(i, min(plotted), max(plotted), color="#c0cfda", lw=2, zorder=1)
                for label, x in zip(labels, plotted, strict=True):
                    axes[j].scatter(
                        x,
                        i,
                        s=68,
                        edgecolors="white",
                        linewidth=0.8,
                        color=colors[label],
                        zorder=3,
                        label=label.capitalize() if i == 0 else None,
                    )
        for axis in axes:
            axis.set_yticks(range(len(names)), [LABELS.get(n, n) for n in names])
            axis.set_ylim(len(names) - 0.5, -0.5)
            axis.tick_params(length=0, pad=6, colors="#233a53", labelsize=10)
            axis.grid(axis="x", color="#e1e9ee")
            for spine in axis.spines.values():
                spine.set_visible(False)
    panels[0, 0].legend(
        ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.16, 1.10), fontsize=12
    )
    figure.text(
        0.044,
        0.044,
        "Mean over photos. Top compares each image with its own decode. Bottom compares each modified decode with its clean decode.",
        fontsize=12,
        color="#455b70",
    )
    figure.savefig(destination / "photos.png")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("search", "replay", "report"))
    parser.add_argument("models", nargs="+")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--tag", default="photos256")
    args = parser.parse_args()
    assert args.tag.replace("_", "").isalnum() and args.tag.startswith("photos")
    assert 0 < args.count <= 1000 and args.steps > 0 and args.batch > 0
    assert 64 <= args.size <= 1024 and args.size % 16 == 0
    assert all(n in MODELS or (len(n) == 4 and n.isdigit()) for n in args.models)
    directory = BASE / args.tag
    if args.action == "report":
        report(directory, args.models)
    else:
        for name in args.models:
            if args.action == "search":
                search(directory, name, args)
            else:
                replay(directory, name, args.batch)


if __name__ == "__main__":
    main()
