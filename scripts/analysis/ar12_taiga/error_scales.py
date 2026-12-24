"""Partition reconstruction error at fixed spatial scales on both 1,000-image sets."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from confirm import DIGEST, FROZEN, QUALITY_BATCH_SIZE, reference
from image_outcomes import saved, scores
from paired import DATASETS, ROOT
from seed_variation import read_predictions
from verify_release import read, unique

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
SOURCES = {"h3": "H3", "flux": "FLUX.2"}
LEVELS = ("stock", "high", "medium")
FIELDS = ("total", "frame", "regional", "local", "detail")


def components(errors: Tensor) -> Tensor:
    """Orthogonal partition of squared error from spatial averages.

    args:
        errors: [B,3,1024,1024] RGB errors, integer levels -255 to 255 in float32
    returns:
        values: [B,5] float64 total MSE, constant, 32px blocks, 4px blocks,
            and within-4px errors, ordered by FIELDS. Last four terms sum to total.
    """
    if errors.shape[1:] != (3, 1024, 1024) or errors.dtype != torch.float32:
        raise ValueError("Expected float32 RGB on the 1024 grid")

    def energy(values: Tensor) -> Tensor:
        """[B,3,H,W] to [B] averages of squares in the original units."""
        return values.square().mean((1, 2, 3), dtype=torch.float64)

    pixels = energy(errors)
    blocks = functional.avg_pool2d(errors, 4, 4)
    small = energy(blocks.double())
    blocks = functional.avg_pool2d(blocks, 8, 8)
    large = energy(blocks.double())
    constant = energy(blocks.double().mean((2, 3), keepdim=True))
    parts = torch.stack([pixels, constant, large - constant, small - large, pixels - small], 1)
    return parts


def validate(values: np.ndarray, expected: np.ndarray, from_bytes: bool = False) -> None:
    """Match [N,5] spatial energy terms to prior per-image PSNR [N] on the same RGB bytes."""
    if values.shape != (len(expected), 5) or np.min(values) < -1e-10:
        raise ValueError("Expected nonnegative squared errors")
    np.testing.assert_allclose(values[:, 1:].sum(1), values[:, 0], rtol=1e-12, atol=1e-12)
    if from_bytes:
        normalized_rms = 10 ** (-expected / 20)
        byte_rms = np.sqrt(values[:, 0]) / 255
        np.testing.assert_allclose(byte_rms, normalized_rms, rtol=0, atol=np.finfo(np.float32).eps)
    else:
        np.testing.assert_allclose(-10 * np.log10(values[:, 0] / 255**2), expected, rtol=0, atol=1e-5)


def check_cases(values: np.ndarray, source: str, effort: str) -> None:
    """Check [1000,5] means against the independent NumPy reduction on visual cases."""
    for row in read("reconstruction_cases_" + source)["rows"]:
        total, constant, regional, _, _ = values[row["index"]]
        before = row["scores"][effort]
        np.testing.assert_allclose(
            [total, constant, constant + regional],
            [before[k] for k in ("mse", "constant_mse", "block_mse")],
            atol=1e-9,
            rtol=1e-12,
        )


def collect_inputs(source: str, dataset: str) -> tuple[Tensor, Path, dict]:
    """Return clean targets [1000,1024,1024,3] uint8 RGB, recorded score path and selections."""
    dataset_name = DATASETS[dataset]
    target = np.load(BENCHMARK_DATA_DIRECTORY / dataset_name / "rgb.npy", mmap_mode="c")
    if hashlib.sha256(target).hexdigest() != (DIGEST if dataset == "axis" else FROZEN):
        raise ValueError("Reference bytes have changed")
    rows = saved()
    studies = {
        level: unique(rows, source=source, effort=level, dataset=dataset) for level in LEVELS[1:]
    }
    return torch.from_numpy(target), ROOT / dataset_name, studies


def compress(values: np.ndarray) -> dict:
    """Convert the [1000,5] arrays into named, unrounded vectors for a reusable ledger."""
    return {name: values[:, i].tolist() for i, name in enumerate(FIELDS)}


@torch.inference_mode()
def selected(source: str, dataset: str) -> None:
    """Compute seed-917 errors from verified selected package outputs on the CPU."""
    truth, folder, studies = collect_inputs(source, dataset)
    output = {}
    order = None
    for level, study in studies.items():
        name = study["draws"][0]
        metadata = json.loads((folder / (name + ".json")).read_bytes())
        assert metadata["sha256"] == study["sha256"] and metadata["seed"] == 917
        images, psnr, edges = read_predictions(folder, metadata)
        ranks = np.argsort(edges, kind="stable")
        if order is not None:
            np.testing.assert_array_equal(ranks, order)
        order = ranks
        batches = []
        for start in range(0, len(truth), QUALITY_BATCH_SIZE):
            section = slice(start, start + QUALITY_BATCH_SIZE)
            prediction = torch.from_numpy(images[section].copy())
            errors = prediction.float() - truth[section].float()
            batches.append(components(errors.permute(0, 3, 1, 2)))
        values = torch.cat(batches).numpy()
        validate(values, psnr)
        if dataset == "axis":
            check_cases(values, source, level)
        output[level] = dict(
            name=name, sha256=study["sha256"], rgb=metadata["rgb_sha256"], values=compress(values)
        )
        print(source, dataset, level, values.mean(axis=0), flush=True)
    info = dict(source=source, dataset=dataset, seed=917, selections=output, order=order.tolist())
    write(OUTPUT / f"scales_{source}_{dataset}.json", info)


def write(path: Path, values: dict) -> None:
    """Keep earlier observations in place and use an atomic file replacement for new ones."""
    payload = json.dumps(values, allow_nan=False, separators=(",", ":")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text()) != values:
        raise ValueError(f"Preserve the original observation {path}")
    pending = path.with_suffix(".pending")
    pending.write_text(payload)
    pending.replace(path)


@torch.inference_mode()
def native(source: str, dataset: str) -> None:
    """Replay the original eager native decoder with its benchmark batch size on one GPU."""
    truth, folder, studies = collect_inputs(source, dataset)
    record = json.loads((OUTPUT / f"scales_{source}_{dataset}.json").read_bytes())
    assert record["source"] == source and record["dataset"] == dataset and record["seed"] == 917
    baseline = source + "_stock_917"
    for key, study in studies.items():
        assert (
            record["selections"][key]["sha256"] == study["sha256"]
            and study["reference"] == baseline
        )
    expected = scores(folder, baseline, False)["psnr"]
    codes = torch.from_numpy(
        np.load(BENCHMARK_DATA_DIRECTORY / folder.name / (source + ".npy"), mmap_mode="c")
    )
    assert codes.dtype == torch.float32 and len(codes) == len(truth) == 1000
    _, decode, _ = reference(source + "_stock")
    batches = []
    normalized_scores = []
    torch.manual_seed(917)
    for target, latents in zip(
        truth.split(QUALITY_BATCH_SIZE), codes.split(QUALITY_BATCH_SIZE), strict=True
    ):
        native_rgb = decode(latents.cuda()).float().clamp(0, 1).mul(255).round()
        target_rgb = target.cuda().permute(0, 3, 1, 2).float()
        errors = native_rgb - target_rgb
        normalized_error = native_rgb.div(255) - target_rgb.div(255)
        mse = normalized_error.double().square().mean((1, 2, 3)).clamp_min(1e-12)
        normalized_scores.append((-10 * mse.log10()).cpu())
        batches.append(components(errors).cpu())
        del errors, native_rgb, target_rgb, normalized_error
    values = torch.cat(batches).numpy()
    normalized = torch.cat(normalized_scores).numpy()
    np.testing.assert_allclose(normalized, expected, rtol=0, atol=1e-9)
    byte_scores = -10 * np.log10(values[:, 0] / 255**2)
    print("Maximum normalization difference in dB", np.max(np.abs(byte_scores - expected)))
    validate(values, expected, from_bytes=True)
    if dataset == "axis":
        check_cases(values, source, "stock")
    record["selections"]["stock"] = dict(name=baseline, values=compress(values))
    print(source, dataset, "stock", values.mean(axis=0), flush=True)
    write(PHASE / f"scales_{source}_{dataset}.json", record)


def groups(data: dict) -> list[tuple[str, np.ndarray]]:
    """Name the full set and the lowest and highest fifths of target detail."""
    order = np.array(data["order"])
    np.testing.assert_array_equal(np.sort(order), np.arange(1000))
    return [("All", order), ("Smooth", order[:200]), ("Textured", order[-200:])]


def report() -> str:
    """Summarize the conditional contributions and retain the same absolute error scale."""
    lines = [
        "# Taiga · Contributions to squared RGB error",
        "",
        "Compare the selected High and Medium CUDA graphs with the native eager decoder on exactly the same clean native means. Use 1,000 Axis v1 1k images and 1,000 reserved 4KLSDB photos, 1024², BF16, no HFF and seed 917. H3 High is 0188 EMA at two calls with shift 2/3, correction 0.66 and noise 1. Medium is 0194 raw, one fixed call, noise 1. FLUX.2 uses raw High 0189 and Medium 0191 at three calls with shift 5/6, correction 0.4 and 0.55, noise 0.75 and 0.3 respectively.",
        "",
        "Subtract the target from the rounded reconstruction. For each channel, take averages on nested 4² and 32² pixel grids, then the whole frame. At each level the mean squared error equals the mean squared error of the averages plus the average within-group variance. The four terms below add exactly to the total before rounding. All errors are in squared 8-bit levels. PSNR averages separately per image and can change in the opposite direction to pooled MSE.",
        "",
        "The signed changes compare Taiga minus stock. Regions is the variance of the 32² means. Local is the variance of the 4² means around their 32² means. Detail is the remaining variance within 4². The win count compares the squared error of 32² block averages including the frame mean. The paired standard errors use whole images at fixed model and seed. Smooth and textured select the lowest and highest fifths by the gradient of the original RGB luminance.",
        "",
    ]
    registry = saved()
    for source, label in SOURCES.items():
        for dataset in DATASETS:
            data = read(f"scales_{source}_{dataset}")
            assert data["dataset"] == dataset and data["source"] == source
            models = data["selections"]
            arrays = {
                key: np.stack([np.array(models[key]["values"][f]) for f in FIELDS], axis=1)
                for key in LEVELS
            }
            for key in LEVELS[1:]:
                earlier = unique(registry, source=source, effort=key, dataset=dataset)
                assert models[key]["sha256"] == earlier["sha256"]
                assert (
                    int((arrays[key][:, 0] < arrays["stock"][:, 0]).sum())
                    == earlier["all_images"]["wins"]
                )
            title = "Axis" if dataset == "axis" else "Reserved"
            lines.extend(
                [
                    f"## {label} · {title}",
                    "",
                    "| Original images | Decoder | Total | Frame | Regions | Local | Detail | Δ total ± SE | Δ block means ± SE | Block wins |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for name, ids in groups(data):
                for key, values in arrays.items():
                    before = arrays["stock"][ids]
                    current = values[ids]
                    diff = current - before
                    means = diff[:, 1:3].sum(1)
                    result = " | ".join(f"{m:.4f}" for m in current.mean(0))
                    change = (
                        "— | — | —"
                        if key == "stock"
                        else f"{estimate(diff[:, 0])} | {estimate(means)} | {sum(means < 0)}/{len(ids)}"
                    )
                    lines.append(f"| {name} | {key.title()} | {result} | {change} |")
            lines.append("")
    return "\n".join(lines)


def estimate(changes: np.ndarray) -> str:
    """Present an image-level paired mean and standard error on a [N] vector."""
    return f"{changes.mean():+.4f} ± {changes.std(ddof=1) / math.sqrt(len(changes)):.4f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("selected", "native", "report"))
    parser.add_argument("source", nargs="?", choices=SOURCES)
    parser.add_argument("dataset", nargs="?", choices=DATASETS)
    args = parser.parse_args()
    if args.study == "report":
        text = report()
        print(text)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / "taiga_scales.md").write_text(text)
    else:
        if not args.source or not args.dataset:
            parser.error("Choose a source and dataset")
        (selected if args.study == "selected" else native)(args.source, args.dataset)
