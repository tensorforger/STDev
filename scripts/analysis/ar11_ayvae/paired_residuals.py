"""Paired image bootstrap for the change in normalized MSE to a fixed AR11 teacher draw."""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).parent))
from coupling import FOLDER


def read(name: str, full: bool) -> tuple[np.ndarray, tuple]:
    """Read [N,2,32,H,W] standardized CPU residuals and the draw identity."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", name):
        raise ValueError(name)
    folder = FOLDER / "full" if full else FOLDER
    path = folder / f"{name}.safetensors"
    info = json.loads(path.with_suffix(".json").read_text())
    values = load_file(path)["residual"]
    expected = (8, 2, 32, 128, 128) if full else (32, 2, 32, 32, 32)
    if values.shape != expected or info.get("full", False) != full:
        raise ValueError(f"{name} has shape {values.shape} or unexpected crop convention")
    return values, (info["source"], info.get("condition", "low"), info["seed"])


def compare(reference: str, left: str, right: str, full: bool = False) -> dict:
    """Compare two models on identical images, retaining paired noises within an image."""
    teacher, identity = read(reference, full)
    errors = []
    for candidate in (left, right):
        samples, key = read(candidate, full)
        if key != identity:
            raise ValueError(f"The benchmark, source and seed must match {identity}, got {key}")
        errors.append(np.square(samples.astype(np.float64) - teacher).mean((1, 2, 3, 4)))
    difference = errors[1] - errors[0]
    generator = np.random.default_rng(116)
    samples = generator.choice(difference, size=(10000, len(difference)))
    interval = np.quantile(samples.mean(1), (0.025, 0.975))
    return dict(
        reference=reference,
        first=left,
        second=right,
        full=full,
        images=len(difference),
        first_mse=float(errors[0].mean()),
        second_mse=float(errors[1].mean()),
        change=float(difference.mean()),
        interval=interval.tolist(),
        improved=int((difference < 0).sum()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("models", nargs="+", help="Consecutive pairs of cached diagnostic stems")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if len(args.models) % 2:
        parser.error("Pass model pairs")
    for first, second in zip(args.models[::2], args.models[1::2], strict=True):
        print(json.dumps(compare(args.reference, first, second, args.full), allow_nan=False))


if __name__ == "__main__":
    main()
