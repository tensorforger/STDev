"""Separate matte and color contributions to continuous black/white compositing error."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from compare import folder

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "composition"
DATA = BENCHMARK_DATA_DIRECTORY / "rgba_layers_v1"
NATIVE = 1024
BINS = (0, 1, 5, 16, 32, 64, 96, 128, 160, 192, 224, 240, 251, 255, 256)


def contributions(original: torch.Tensor, predicted: torch.Tensor) -> dict[str, torch.Tensor]:
    """Two [B,H,W,4] straight RGBA in [0,1] to exact continuous per-pixel errors [B,H,W]."""
    color = original[..., :3]
    alpha = original[..., 3:4]
    guess = predicted[..., :3]
    matte = predicted[..., 3:4]
    error = matte - alpha
    color_term = alpha * (guess - color)
    opacity_term = error * (guess - 0.5)
    centered = color_term + opacity_term
    lower_bound = 0.25 * error[..., 0].square()
    rgb = color_term.square().mean(-1)
    opacity = opacity_term.square().mean(-1) + lower_bound
    interaction = (color_term * opacity_term).mean(-1) * 2
    total = lower_bound + centered.square().mean(-1)
    black = matte * guess - alpha * color
    white = black - error
    check = (black.square() + white.square()).mean(-1) * 0.5
    assert (total - check).abs().amax() < 1e-6
    assert (total - rgb - opacity - interaction).abs().amax() < 1e-6
    return dict(
        mse=total,
        alpha_floor=lower_bound,
        with_true_alpha=rgb,
        matte_at_predicted_color=opacity,
        interaction=interaction,
        opacity_mae=error[..., 0].abs(),
        coverage_bias=error[..., 0],
    )


def reduce(values: dict[str, torch.Tensor], mask: torch.Tensor) -> dict:
    """Average each [B,H,W] error on a shared [B,H,W] bool region and express the MSE shares."""
    count = int(mask.sum())
    record = {
        key: float((v * mask).sum(dtype=torch.float64)) / max(1, count) for key, v in values.items()
    }
    record["pixels"] = count
    return record


def add(records: dict, key: str, values: dict[str, torch.Tensor], mask: torch.Tensor) -> None:
    """Pool pixel-weighted [B,H,W] fields for a [B,H,W] mask across batches."""
    item = reduce(values, mask)
    count = item.pop("pixels")
    record = records.setdefault(key, dict(pixels=0))
    record["pixels"] += count
    for name, value in item.items():
        record[name] = record.get(name, 0) + value * count


def finish(records: dict) -> dict:
    result = {}
    for key, record in records.items():
        count = record["pixels"]
        if not count:
            continue
        row = {k: v / count for k, v in record.items() if k != "pixels"}
        row.update(pixels=count)
        if row["mse"] > 0:
            row.update(
                share={
                    k: row[k] / row["mse"]
                    for k in (
                        "alpha_floor",
                        "with_true_alpha",
                        "matte_at_predicted_color",
                        "interaction",
                    )
                }
            )
        result[key] = row
    return result


@torch.inference_mode()
def analyze(name: str, truth: np.ndarray, groups: np.ndarray) -> dict:
    """Evaluate native color layers only, before final composite rounding."""
    path = folder(name)
    metadata = json.loads((path / "metrics.json").read_text())
    output = OUT / (name + ".json")
    if output.exists():
        record = json.loads(output.read_text())
        if record["settings"] == metadata["settings"]:
            return record
    guess = np.load(path / "roundtrips.npy", mmap_mode="c").reshape(-1, 256, 256, 4)
    assert guess.dtype == truth.dtype == np.uint8
    records = {}
    counts = torch.zeros(256, dtype=torch.float64)
    totals = {k: torch.zeros_like(counts) for k in ("prediction", "absolute", "squared", "mse")}
    for label in np.unique(groups):
        indices = np.flatnonzero(groups == label)
        for start in range(0, len(indices), 32):
            rows = indices[start : start + 32]
            target = torch.from_numpy(truth[rows])
            x = target.float() / 255
            y = torch.from_numpy(guess[rows]).float() / 255
            fields = contributions(x, y)
            a = x[..., 3]
            pooled = a[:, None]
            maximum = torch.nn.functional.max_pool2d(pooled, 3, 1, 1)
            minimum = -torch.nn.functional.max_pool2d(-pooled, 3, 1, 1)
            edge = (maximum - minimum > 8 / 255)[:, 0]
            full = torch.ones_like(edge)
            add(records, "native", fields, full)
            add(records, str(label), fields, full)
            add(records, "edge", fields, edge)
            add(records, "flat_empty", fields, (a == 0) & ~edge)
            add(records, "flat_opaque", fields, (a == 1) & ~edge)
            add(records, "flat_partial", fields, (a > 0) & (a < 1) & ~edge)
            alpha = target[..., 3].flatten().long()
            counts += torch.bincount(alpha, minlength=256)
            for key, values in dict(
                prediction=y[..., 3],
                absolute=fields["opacity_mae"],
                squared=fields["alpha_floor"] * 4,
                mse=fields["mse"],
            ).items():
                totals[key] += torch.bincount(
                    alpha, weights=values.flatten().double(), minlength=256
                )
    assert int(counts.sum()) == NATIVE * 2 * 256 * 256
    profile = {}
    for lo, hi in zip(BINS, BINS[1:]):
        n = int(counts[lo:hi].sum())
        if n > 0:
            profile[f"{lo}-{hi - 1}"] = dict(
                count=n,
                target=float(counts[lo:hi] @ torch.arange(lo, hi, dtype=torch.float64)) / (n * 255),
                **{k: float(v[lo:hi].sum()) / n for k, v in totals.items()},
            )
    record = dict(settings=metadata["settings"], groups=finish(records), calibration=profile)
    output.write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(exist_ok=True, parents=True)
    truth = np.load(DATA / "rgba.npy", mmap_mode="c").reshape(-1, 256, 256, 4)
    assets = json.loads((DATA / "manifest.json").read_text())["assets"]
    assert all(row["trusted"] for row in assets[:NATIVE])
    labels = np.repeat([row["kind"] for row in assets[:NATIVE]], 2)
    for name in args.names:
        record = analyze(name, truth, labels)
        for category in ("native", "edge"):
            row = record["groups"][category]
            print(
                name,
                category,
                "RMS in levels",
                round(row["mse"] ** 0.5 * 255, 4),
                "MSE shares",
                {k: round(v, 5) for k, v in row.get("share", {}).items()},
                flush=True,
            )


if __name__ == "__main__":
    main()
