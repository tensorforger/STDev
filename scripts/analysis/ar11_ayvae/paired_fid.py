"""Estimate image sensitivity of paired AR11 patch FID differences.

The covariance uses all native patches. Perturb one image's weight on both
sides of the comparison at once. The reported first-order standard error
describes local sensitivity to image composition at the empirical sample,
excluding training seeds, finite-sample bias and model selection effects.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar11_ayvae" / "paired"
FEATURES = ROOT / "features"
ESTIMATES = ROOT / "estimates"


@dataclass
class Distribution:
    """Centered patch features and their first two moments."""

    mean: np.ndarray
    centered: np.ndarray
    covariance: np.ndarray

    @classmethod
    def from_samples(cls, images: np.ndarray) -> "Distribution":
        if images.ndim != 3 or len(images) < 2:
            raise ValueError(f"Expected ordered [image,patch,feature] arrays, got {images.shape}")
        samples = images.astype(np.float64).reshape(-1, images.shape[-1])
        mean = samples.mean(axis=0)
        samples -= mean
        return cls(mean, samples.reshape(images.shape), samples.T @ samples / (len(samples) - 1))

    def influence(self, mean_gradient: np.ndarray, covariance_gradient: np.ndarray) -> np.ndarray:
        """Derivative per image using the same fixed correction for sample covariance."""
        images, patches, features = self.centered.shape
        rows = self.centered.reshape(-1, features)
        result = rows @ mean_gradient
        quadratic = np.einsum("ij,ij->i", rows @ covariance_gradient, rows)
        result += quadratic * (len(rows) / (len(rows) - 1))
        grouped = result.reshape(images, patches).mean(axis=1)
        return grouped - grouped.mean()


def symmetric(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) * 0.5


def root_pair(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric square root and inverse root for a positive definite covariance."""
    values, vectors = np.linalg.eigh(symmetric(matrix))
    if values.min() <= 0:
        raise ValueError(f"Nonpositive eigenvalue {values.min()}, increase the ridge")
    roots = np.sqrt(values)
    return (vectors * roots) @ vectors.T, (vectors / roots) @ vectors.T


def score(
    real: Distribution, generated: Distribution, ridge: float = 0.0
) -> tuple[float, np.ndarray]:
    """Return patch FID and one joint derivative for every image on a paired dataset."""
    if real.centered.shape != generated.centered.shape:
        raise ValueError("Both inputs must use the same set of matched images and patches")
    identity = np.eye(real.mean.size)
    first, second = [record.covariance + ridge * identity for record in (real, generated)]
    square_root, inverse_root = root_pair(first)
    middle, inverse_middle = root_pair(square_root @ second @ square_root)
    difference = real.mean - generated.mean
    value = difference @ difference + np.trace(first + second - 2 * middle)
    first_gradient = identity - symmetric(inverse_root @ middle @ inverse_root)
    second_gradient = identity - symmetric(square_root @ inverse_middle @ square_root)
    influence = real.influence(2 * difference, first_gradient)
    influence += generated.influence(-2 * difference, second_gradient)
    return float(value), influence


def estimate(path: Path, real: Distribution, ridge: float) -> dict:
    """Write analytical image sensitivities after checking against a canonical benchmark."""
    features = load_file(path)
    value, influence = score(real, Distribution.from_samples(features["features"]), ridge)
    settings = json.loads(path.with_suffix(".json").read_text())
    reference = settings["reference_patch_fid"]
    if abs(reference - value) > 0.001:
        raise ValueError(f"{path.stem} recovered {value} vs {reference}")
    psnr = features["psnr"].astype(np.float64)
    if abs(settings["reference_psnr"] - psnr.mean()) > 0.001:
        raise ValueError(f"{path.stem} PSNR differs from the original benchmark")
    record = dict(
        name=path.stem,
        patch_fid=value,
        reference_patch_fid=reference,
        psnr=psnr.mean().item(),
        images=len(influence),
        ridge=ridge,
    )
    ESTIMATES.mkdir(parents=True, exist_ok=True)
    save_file(dict(influence=influence, psnr=psnr), ESTIMATES / path.name)
    (ESTIMATES / path.with_suffix(".json").name).write_text(json.dumps(record, indent=2))
    return record


def compare(first: str, second: str) -> dict:
    """Second minus first for both metrics, with all patches grouped by image."""
    paths = [ESTIMATES / f"{name}.safetensors" for name in (first, second)]
    left, right = [load_file(path) for path in paths]
    a, b = [json.loads(path.with_suffix(".json").read_text()) for path in paths]
    if a["ridge"] != b["ridge"] or a["images"] != b["images"]:
        raise ValueError("Incompatible perturbation settings")
    difference = right["influence"] - left["influence"]
    psnr = right["psnr"] - left["psnr"]
    return dict(
        first=first,
        second=second,
        patch_fid_difference=b["patch_fid"] - a["patch_fid"],
        patch_fid_local_se=float(difference.std(ddof=1) / math.sqrt(len(difference))),
        psnr_difference=float(psnr.mean()),
        psnr_se=float(psnr.std(ddof=1) / math.sqrt(len(psnr))),
        psnr_improved_fraction=float((psnr > 0).mean()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--ridge", type=float, default=0.0)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if not args.reuse:
        real = Distribution.from_samples(load_file(FEATURES / "real.safetensors")["features"])
        for name in args.names:
            record = estimate(FEATURES / f"{name}.safetensors", real, args.ridge)
            print(json.dumps(record), flush=True)
    for name in args.names[1:]:
        print(json.dumps(compare(args.names[0], name)), flush=True)


if __name__ == "__main__":
    main()
