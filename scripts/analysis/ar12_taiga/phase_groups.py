"""Measure periodic luminance bias by the detail level of the corresponding original images."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

AXIS = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/confirmation/axis_v1_1k_taiga"


def compare(name: str, folder: Path = AXIS) -> dict:
    """Separate coherent phase bias from incidental per-image error in paired 16×16 averages."""
    path = folder / (name + ".safetensors")
    record = json.loads(path.with_suffix(".json").read_bytes())
    if record["dataset"] != folder.name or (record["seed"], record["hff"], record["count"]) != (
        917,
        None,
        1000,
    ):
        raise ValueError(path)
    with safe_open(path, framework="numpy") as package:
        known = package.get_tensor("psnr")
        if "phase_error" not in package.keys():
            path = folder / "fidelity" / path.name
    with safe_open(path, framework="numpy") as package:
        np.testing.assert_allclose(package.get_tensor("psnr"), known, rtol=0, atol=1e-5)
        phase = package.get_tensor("phase_error").astype(np.float64)
        strength = package.get_tensor("boundary_gradient")[:, 1, 0].astype(np.float64) / (
            2 * 1023 * 1024
        )
    if (
        phase.shape != (1000, 16, 16)
        or strength.shape != (1000,)
        or not np.isfinite(phase).all()
        or not np.isfinite(strength).all()
    ):
        raise ValueError(name)
    grid = phase - phase.mean((1, 2), keepdims=True)
    average = grid.mean(axis=0)
    total = average.std()
    if total <= 0:
        raise ValueError("No grid pattern to project onto")
    projection = (grid * average).mean((1, 2)) / total
    buckets = np.array_split(np.argsort(strength, kind="stable"), 5)
    groups = [float(grid[ids].mean(axis=0).std()) for ids in buckets]
    return dict(
        name=name,
        source=record["source"],
        phase=float(total),
        quintiles=groups,
        correlation=float(np.corrcoef(projection, strength)[0, 1]),
        strength=[float(strength[ids].mean()) for ids in buckets],
    )


def table(numbers: list[int], stock: bool = True, fused: bool = False) -> str:
    """Format one matched table of seed-917 optimized BF16 graphs on clean Axis means."""
    keys = ["h3_stock_917", "flux_stock_917"] if stock else []
    option = "_context_rgb" if fused else ""
    keys.extend(f"run_{n:04d}_model_bfloat16{option}_optimized_graph_917" for n in numbers)
    text = "| Source | Run | All | Smoothest | Q2 | Q3 | Q4 | Most detailed | Correlation |\n"
    text += "|---|---|---:|---:|---:|---:|---:|---:|---:|\n"
    anchor = None
    for name in keys:
        report = compare(name)
        if anchor is None:
            anchor = report["strength"]
        np.testing.assert_allclose(report["strength"], anchor, rtol=1e-6, atol=1e-7)
        trial = name.split("_")[1] if name.startswith("run_") else "Stock"
        columns = [report["phase"], *report["quintiles"], report["correlation"]]
        text += (
            f"| {report['source']} | {trial} | " + " | ".join(f"{v:.3f}" for v in columns) + " |\n"
        )
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="+")
    parser.add_argument("--no-stock", action="store_true")
    parser.add_argument("--fused", action="store_true")
    args = parser.parse_args()
    print(table(args.numbers, not args.no_stock, args.fused))
