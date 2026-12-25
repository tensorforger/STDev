"""Separate repeatable luma errors at the 2, 4, 8 and 16-pixel synthesis periods."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open


def profile(bias: np.ndarray) -> dict[str, float]:
    """Per-image [N,16,16] luma errors in byte units to orthogonal periodic components."""
    if bias.ndim != 3 or bias.shape[1:] != (16, 16) or len(bias) < 2:
        raise ValueError(bias.shape)
    centered = bias.astype(np.float64) - bias.mean(axis=(1, 2), dtype=np.float64, keepdims=True)
    fixed = centered.mean(axis=0)
    square = (fixed**2).mean()
    per_example = (centered**2).mean(axis=(1, 2))
    unbiased = (len(bias) * square - per_example.mean()) / (len(bias) - 1)
    result = dict(
        rms=math.sqrt(square),
        coherent=math.sqrt(max(unbiased, 0.0)),
        median=float(np.median(np.sqrt(per_example))),
    )
    previous = 0.0
    for period in (2, 4, 8, 16):
        reduced = fixed.reshape(16 // period, period, 16 // period, period).mean(axis=(0, 2))
        energy = (reduced**2).mean()
        result[f"p{period}"] = math.sqrt(max(energy - previous, 0.0))
        previous = energy
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    print(
        "| Route | RMS | Debiased | Per-image median | P2 | P4 | P8 | P16 | 16-grid gradient ratio |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for path in args.paths:
        with safe_open(path.with_suffix(".safetensors"), framework="np") as data:
            values = profile(data.get_tensor("phase_error"))
        row = json.loads(path.with_suffix(".json").read_text())
        if abs(row["phase_rms_levels"] - values["rms"]) > 1e-6:
            raise ValueError(path)
        values["boundary"] = row["boundary_ratio_16"]
        print(f"| {path.stem} | " + " | ".join(f"{x:.4f}" for x in values.values()) + " |")


if __name__ == "__main__":
    main()
