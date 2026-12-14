"""Measure sensitivity to the same latent perturbation as local image contrast changes."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "analysis" / "ar09_vae"))
from noise import decode, encode, load_images, model_for

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "noise"


def gradient(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centered differences of an RGB image [H,W,3] in [0,255], same units per pixel."""
    horizontal = cv2.filter2D(image, -1, np.array([[-0.5, 0, 0.5]], dtype=np.float32))
    vertical = cv2.filter2D(image, -1, np.array([[-0.5], [0], [0.5]], dtype=np.float32))
    return horizontal, vertical


def blocks(image: np.ndarray) -> np.ndarray:
    """[H,W,C] maps to [blocks,64,C] over an aligned 8×8 partition."""
    h, w, c = image.shape
    return image.reshape(h // 8, 8, w // 8, 8, c).transpose(0, 2, 1, 3, 4).reshape(-1, 64, c)


def translation(clean: np.ndarray, error: np.ndarray, edges: np.ndarray) -> dict[str, float]:
    """Fit one small translation per block, predict RGB error on disjoint checkerboard pixels."""
    dx, dy = gradient(clean)
    design = np.stack([blocks(dx), blocks(dy)], axis=-1).astype(np.float64)
    target = blocks(error).astype(np.float64)
    mask = blocks(edges[..., None].astype(float))
    checker = np.indices((8, 8)).sum(0).reshape(-1) % 2

    def fit(features: np.ndarray) -> np.ndarray:
        """Fit [blocks,64,3,P] and return held-out [blocks,64,3] squared residuals."""
        prediction = np.zeros_like(target)
        width = features.shape[-1]
        for parity in [0, 1]:
            train = checker == parity
            a = features[:, train].reshape(len(features), -1, width)
            b = target[:, train].reshape(len(features), -1, 1)
            normal = a.transpose(0, 2, 1) @ a
            weights = np.linalg.solve(normal + np.eye(width)[None] * 1e-3, a.transpose(0, 2, 1) @ b)
            prediction[:, ~train] = (
                features[:, ~train].reshape(len(features), -1, width) @ weights
            ).reshape(len(features), 32, 3)
        return (prediction - target) ** 2

    residual = fit(design)
    color = np.broadcast_to(np.eye(3)[None, None], (*target.shape, 3))
    intensity = blocks(clean).astype(np.float64)
    intensity -= intensity.mean(1, keepdims=True)
    controls = np.concatenate([color, intensity[..., None]], axis=-1)
    baseline = fit(controls)
    joint = fit(np.concatenate([controls, design], axis=-1))
    return dict(
        shift_r2=float(1 - residual.sum() / max(1e-12, (target**2).sum())),
        edge_shift_r2=float(1 - (residual * mask).sum() / max(1e-12, (target**2 * mask).sum())),
        incremental_r2=float(1 - joint.sum() / max(1e-12, baseline.sum())),
        incremental_edge_r2=float(1 - (joint * mask).sum() / max(1e-12, (baseline * mask).sum())),
    )


def measure(original: np.ndarray, clean: np.ndarray, noisy: np.ndarray) -> dict[str, float]:
    """Three RGB arrays [H,W,3] on [0,255]. Region masks are independent of the model."""
    dx, dy = gradient(cv2.GaussianBlur(original, (7, 7), 1.0))
    score = (dx**2 + dy**2).mean(2)
    order = np.argsort(score.ravel(), kind="stable")
    flat = order[: len(order) // 2]
    sharp = order[-(len(order) // 10) :]
    mask = np.zeros(score.size, dtype=bool)
    mask[sharp] = True
    error = noisy - clean
    energy = (error**2).mean(2).ravel()
    return dict(
        rms=float(np.mean(energy) ** 0.5),
        flat=float(np.mean(energy[flat]) ** 0.5),
        edge=float(np.mean(energy[sharp]) ** 0.5),
        fraction=float(energy[sharp].sum() / energy.sum()),
        flat_fraction=float(energy[flat].sum() / energy.sum()),
        **translation(clean, error, mask.reshape(score.shape)),
    )


def read(path: Path) -> np.ndarray:
    """Return one RGB [H,W,3] PNG on [0,255] as float32."""
    with Image.open(path) as image:
        return np.array(image, dtype=np.float32)


def axis(name: str) -> dict:
    folder = ROOT / "axis_0350_cpu"
    original = read(BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_flux2_2x" / "ground_truth" / "0350.png")
    clean = read(folder / f"{name}_mean_0.png")
    return {
        key: measure(original, clean, read(folder / f"{name}_{key}.png"))
        for key in ["mean_10", "channel_10"]
    }


@torch.inference_mode()
def sweep(name: str) -> dict:
    model = model_for(name, "cpu")
    path = ROOT / "4klsdb_256_64_24_cpu" / name / "metrics.json"
    crops = load_images("4klsdb", 64, 256)
    if path.exists():
        calibration = json.loads(path.read_text())
        deviation = torch.tensor(calibration["deviation"])[None, :, None, None]
    else:
        codes = torch.cat([encode(model, x) for x in crops.split(2)])
        deviation = codes.std((0, 2, 3), keepdim=True)
    source = crops[torch.linspace(0, 63, 24).round().long()]
    result = {}
    for contrast in [1.0, 0.25, 0.0]:
        images = (source - 0.5) * contrast + 0.5
        latents = torch.cat([encode(model, x) for x in images.split(2)])
        white = torch.randn(latents.shape, generator=torch.Generator().manual_seed(9))
        clean = torch.cat([decode(model, z, index * 2) for index, z in enumerate(latents.split(2))])
        for fraction in [10, 2] if contrast == 1 else [10]:
            noise = white * deviation * (fraction / 100)
            altered = torch.cat(
                [decode(model, z, index * 2) for index, z in enumerate((latents + noise).split(2))]
            )
            key = f"contrast_{contrast}_noise_{fraction}"
            scores = ((altered - clean) * 255).square().mean((1, 2, 3)).sqrt()
            if contrast == 1:
                batch = [
                    measure(*[x.permute(1, 2, 0).numpy() * 255 for x in row])
                    for row in zip(source, clean, altered, strict=True)
                ]
                result[key] = {k: float(np.mean([row[k] for row in batch])) for k in batch[0]}
                result[key]["per_image"] = batch
            else:
                result[key] = dict(rms=float(scores.mean()), per_image=scores.tolist())
            print(
                name,
                key,
                {k: round(v, 4) for k, v in result[key].items() if k != "per_image"},
                flush=True,
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    assert not torch.cuda.is_available()
    root = ROOT / "edges"
    root.mkdir(exist_ok=True, parents=True)
    for name in args.models:
        result = axis(name) if args.grid else sweep(name)
        if args.grid:
            print(name, {k: round(v, 4) for k, v in result["channel_10"].items()})
        file = "axis0350" if args.grid else "crops"
        (root / f"{name}_{file}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
