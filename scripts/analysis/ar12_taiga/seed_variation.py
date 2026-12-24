"""Quantify how much of each decoder's squared reconstruction error varies with its seed."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

from stdev.paths import BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import DATASETS, ROOT
from verify_release import SEEDS, metrics, read, unique

OUTPUT = RESEARCH_DIRECTORY / "ar12_taiga" / "variation"


def distances(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-image MSE and the unbiased sample variance of signed errors.

    values: [3,B,H,W,3] floating-point errors, with one row per seed.
    returns: mean squared error [3,B], seed variance [B], in squared input units.
    """
    if values.ndim != 5 or values.shape[0] != 3 or values.shape[-1] != 3:
        raise ValueError(values.shape)

    def squared_mean(field: np.ndarray) -> np.ndarray:
        return np.square(field).mean(axis=(-3, -2, -1), dtype=np.float64)

    variance = sum(squared_mean(values[i] - values[j]) for i, j in ((0, 1), (0, 2), (1, 2))) / 6
    return squared_mean(values), variance


def breakdown(samples: np.ndarray, truth: np.ndarray, block: int = 32) -> dict[str, np.ndarray]:
    """Return per-image variance and reconstruction error on the byte grid and block means.

    samples: [3,B,H,W,3] clamped and rounded sRGB, uint8.
    truth: [B,H,W,3] original sRGB in the same order and dtype.
    block: width and height of each averaging region.
    """
    if (
        truth.shape != samples.shape[1:]
        or len(truth.shape) != 4
        or truth.dtype != np.uint8
        or samples.dtype != np.uint8
        or block < 1
    ):
        raise ValueError("Use matching RGB bytes")
    b, h, w, c = truth.shape
    if h % block or w % block:
        raise ValueError("Require complete blocks")
    errors = samples.astype(np.float32)
    errors -= truth
    mse, variance = distances(errors)
    means = errors.reshape(3, b, h // block, block, w // block, block, c).mean(
        axis=(3, 5), dtype=np.float64
    )
    block_mse, block_variance = distances(means)
    return dict(
        mse=mse.mean(0),
        variance=variance,
        block_mse=block_mse.mean(0),
        block_variance=block_variance,
        psnr=-10 * np.log10(np.maximum(mse / 255**2, 1e-12)),
    )


def aggregate(rows: dict[str, np.ndarray], indices: np.ndarray) -> dict:
    """Estimate a ratio of sums with one paired influence value per image at fixed seeds."""
    metrics = {}
    for prefix in ("", "block_"):
        variance = rows[prefix + "variance"][indices]
        mse = rows[prefix + "mse"][indices]
        if np.any(variance < 0) or mse.mean() <= 0 or len(indices) < 2:
            raise ValueError("Cannot estimate the ratio")
        ratio = variance.mean() / mse.mean()
        se = (variance - ratio * mse).std(ddof=1) / math.sqrt(len(indices)) / mse.mean()
        metrics[prefix + "rgb"] = dict(
            rmse=float(np.sqrt(mse.mean())),
            seed_sigma=float(np.sqrt(variance.mean())),
            pair_rms=float(np.sqrt(2 * variance.mean())),
            share=float(ratio),
            se=float(se),
            p95_image_rms=float(np.quantile(np.sqrt(2 * variance), 0.95)),
        )
    metrics["psnr_range"] = float(np.ptp(rows["psnr"][:, indices], axis=0).mean())
    return metrics


def read_predictions(folder: Path, record: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate data identity, archived hash and the ordering used for texture fifths."""
    name = record["name"]
    values = np.load(folder / "replicas" / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    if (
        values.shape != (1000, 1024, 1024, 3)
        or values.dtype != np.uint8
        or not values.flags.c_contiguous
    ):
        raise ValueError(name)
    if hashlib.sha256(values).hexdigest() != record["rgb_sha256"]:
        raise ValueError("Reconstruction bytes changed for " + name)
    with safe_open(folder / (name + ".safetensors"), framework="numpy") as file:
        scores = file.get_tensor("psnr")
        edges = file.get_tensor("boundary_gradient")[:, 1, 0]
    return values, scores, edges


def evaluate(dataset: str, source: str, effort: str, write: bool) -> dict:
    """Read each package only after the choices are fixed. Never use these scores for fitting."""
    from confirm import DIGEST, FROZEN

    name = DATASETS[dataset]
    folder = ROOT / name
    target = np.load(BENCHMARK_DATA_DIRECTORY / name / "rgb.npy", mmap_mode="r", allow_pickle=False)
    if hashlib.sha256(target).hexdigest() != (DIGEST if dataset == "axis" else FROZEN):
        raise ValueError("Reference bytes changed")
    choice = read("status")["selections"][source][effort]
    original = unique(read("results"), key=choice, source=source)
    artifact = unique(
        read("artifacts"),
        source=source,
        effort=effort,
        kind="decoder",
        run=original["name"],
        steps=original["steps"],
    )
    if not original.get("noise"):
        raise ValueError("Select a stochastic decoder")
    answers = []
    for seed in SEEDS:
        path = folder / (Path(artifact["filename"]).stem + f"_optimized_graph_{seed}.json")
        record = json.loads(path.read_bytes())
        metrics(record, name, seed)
        if (
            record["name"] != path.stem
            or not record["graph"]
            or not record["optimized"]
            or any(record[k] != artifact[k] for k in ("run", "source", "effort", "sha256"))
            or any(record[k] != original[k] for k in ("noise", "sampler", "parameters"))
        ):
            raise ValueError(path)
        answers.append(record)
    if len({row["rgb_sha256"] for row in answers}) != 3:
        raise ValueError("No change after switching seeds")
    predictions, measured, edges = zip(
        *(read_predictions(folder, row) for row in answers), strict=True
    )
    for other in edges[1:]:
        np.testing.assert_array_equal(other, edges[0])
    chunks = []
    for start in range(0, 1000, 4):
        portion = slice(start, start + 4)
        chunks.append(breakdown(np.stack([x[portion] for x in predictions]), target[portion]))
    values = {key: np.concatenate([item[key] for item in chunks], axis=-1) for key in chunks[0]}
    np.testing.assert_allclose(values["psnr"], np.stack(measured), atol=1e-5, rtol=0)
    order = np.argsort(edges[0], kind="stable")
    info = dict(
        dataset=name,
        count=1000,
        source=source,
        effort=effort,
        selection=choice,
        sha256=artifact["sha256"],
        seeds=SEEDS,
        bytes=[item["rgb_sha256"] for item in answers],
        hff=None,
        noise=original["noise"],
        sampler=original["sampler"],
        groups=[aggregate(values, index) for index in (order, *np.array_split(order, 5))],
    )
    print(dataset, source, effort, info["groups"][0], flush=True)
    if write:
        OUTPUT.mkdir(exist_ok=True)
        path = OUTPUT / f"{source}_{effort}_{dataset}.json"
        body = json.dumps(info, allow_nan=False, indent=2) + "\n"
        if path.is_file() and path.read_text() != body:
            raise ValueError("Another replay was already published")
        pending = path.with_suffix(".pending")
        pending.write_text(body)
        pending.replace(path)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("source", choices=("h3", "flux"))
    parser.add_argument("effort", choices=("high", "medium"))
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    evaluate(arguments.dataset, arguments.source, arguments.effort, arguments.write)
