"""Compare decoder sensitivity to real Steppe errors and Gaussian errors at identical latent RMS."""

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(Path(__file__).parent))
from edge_response import gradient
from linear_upscale import indices, pixels
from noise import decode, model_for
from protocol import Experiment, file_digest, get_vae, scales, write_json
from seams import gradient_profile
from steppe import read

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "steppe_response"
SEED = 87201
MODES = ("white", "swapped", "steppe", "full")


def masks(rgb: torch.Tensor) -> torch.Tensor:
    """From CPU RGB bytes [N,3,H,W] select bottom 50% and top 10% of blurred gradient energy in [N,2,H,W]."""
    samples = []
    for image in rgb.movedim(1, -1).numpy():
        x, y = gradient(cv2.GaussianBlur(image.astype(np.float32), (7, 7), 1.0))
        score = (x**2 + y**2).mean(2)
        order = np.argsort(score.ravel(), kind="stable")
        regions = np.zeros((2, score.size), dtype=bool)
        regions[0, order[: len(order) // 2]] = True
        regions[1, order[-(len(order) // 10) :]] = True
        samples.append(regions.reshape(2, *score.shape))
    return torch.from_numpy(np.stack(samples))


def rms(z: torch.Tensor) -> torch.Tensor:
    """RMS for each [B,32,H,W] standardized error as [B,1,1,1]."""
    return z.square().mean((1, 2, 3), keepdim=True).sqrt()


def directions(error: torch.Tensor, seed: int) -> dict[str, torch.Tensor]:
    """Direction controls in HR standard deviation units for [N,32,h,w] pairs with even N."""
    assert len(error) % 2 == 0 and rms(error).min() > 0
    white = torch.randn(error.shape, generator=torch.Generator().manual_seed(seed))
    fixed = 0.1 * error / rms(error)
    swapped = fixed.roll(len(fixed) // 2, 0)
    result = dict(white=0.1 * white / rms(white), swapped=swapped, steppe=fixed, full=error)
    for mode, value in result.items():
        if mode != "full":
            torch.testing.assert_close(
                rms(value), rms(value).new_full((len(error), 1, 1, 1), 0.1), atol=2e-6, rtol=0
            )
    return result


def responses(clean: torch.Tensor, noisy: torch.Tensor, regions: torch.Tensor) -> torch.Tensor:
    """From clipped RGB [B,3,H,W] on [0,1] and [B,2,H,W] masks return [B,12] energies per image."""
    delta = (noisy - clean).float()
    energy = delta.square().mean(1)
    whole = energy.mean((1, 2))
    masked = (energy[:, None] * regions).sum((2, 3))
    flats = masked[:, 0] / regions[:, 0].sum((1, 2))
    edges = masked[:, 1] / regions[:, 1].sum((1, 2))
    sharp = masked[:, 1] / energy.sum((1, 2))
    base = torch.stack([whole, flats, edges, sharp], dim=1)
    return torch.cat([base, gradient_profile(delta, 8)], dim=1)


@torch.no_grad()
def measure(name: str, smoke: bool) -> None:
    start = time.monotonic()
    cv2.setNumThreads(1)
    experiment = Experiment(name, smoke)
    high, _ = experiment.maps(True)
    rows = indices(1000)
    stats = experiment.statistics()
    _, spread, _ = scales(stats, "cpu")
    if smoke:
        rows = np.array([0, 1, 2, 3])
        target = torch.from_numpy(high[rows, :, 48:80, 48:80])
        predicted = (
            target
            + torch.randn(target.shape, generator=torch.Generator().manual_seed(7401)) * spread
        )
        from patch_effect import CACHE

        rgb = torch.from_numpy(
            np.load(CACHE / "rgb.npy", mmap_mode="c")[rows, 384:640, 384:640]
        ).movedim(-1, 1)
        device = "cpu"
        model = model_for(name, "cpu")
    else:
        folder = experiment.output / "benchmark"
        record = read(folder / "metrics.json")
        saved = torch.load(
            folder / "predictions.pt", weights_only=True, map_location="cpu", mmap=True
        )
        chosen = [saved["indices"].index(i) for i in rows]
        target = torch.from_numpy(high[rows])
        predicted = saved["predicted"][chosen]
        assert record["settings"]["weights"] == file_digest(experiment.output / "model.safetensors")
        assert read(experiment.output / "train.json")["statistics"] == stats
        details = read(folder / "per_image.json")
        observed = np.array(details["standardized_latent_mse_hr"])[rows]
        np.testing.assert_allclose(
            observed, rms((predicted - target) / spread).flatten().double().square(), rtol=3e-6
        )
        rgb = pixels(True, 1024)
        device = "cuda"
        model = get_vae(name).eval().requires_grad_(False)
    error = (predicted - target) / spread
    trials = directions(error, SEED)
    assert torch.allclose(target + trials["full"] * spread, predicted, atol=5e-6)
    result = {mode: [] for mode in MODES}
    replay = []
    regions = masks(rgb)
    for first in range(0, len(rows), 4):
        part = slice(first, first + 4)
        region = regions[part].to(device)
        current = target[part].to(device)
        clean = decode(model, current).float()
        for mode, delta in trials.items():
            perturbed = predicted[part] if mode == "full" else target[part] + delta[part] * spread
            changed = decode(model, perturbed.to(device)).float()
            stats_batch = responses(clean, changed, region)
            result[mode].extend(stats_batch.cpu().tolist())
            if mode == "full":
                actual = rgb[part].to(device).float() / 255
                quantized = changed.mul(255).round().div(255)
                mse = (quantized.double() - actual.double()).square().mean((1, 2, 3))
                replay.extend((-10 * mse.log10()).tolist())
    output = dict(
        vae=name,
        indices=rows.tolist(),
        modes=result,
        white=hashlib.sha256(trials["white"].numpy()).hexdigest(),
        source=hashlib.sha256(rgb.contiguous().numpy()).hexdigest(),
        rms=rms(error).flatten().tolist(),
        replay=replay,
    )
    if not smoke:
        output.update(
            controls=record["settings"]["controls"],
            weights=record["settings"]["weights"],
            vae_weights=stats["identity"]["weights"],
        )
        output["replay_max"] = float(np.abs(np.array(details["psnr"])[rows] - replay).max())
        write_json(OUTPUT / f"{name}.json", output)
        print(name, "Maximum absolute Steppe PSNR replay difference", output["replay_max"])
        assert output["replay_max"] < 1e-4
    else:
        from edge_response import measure as compare

        reference = compare(
            *[
                x[0].float().movedim(0, -1).cpu().numpy() * s
                for x, s in [(rgb, 1), (clean, 255), (changed, 255)]
            ]
        )
        actual = result["full"][0]
        np.testing.assert_allclose(
            [reference[k] for k in ("rms", "flat", "edge", "fraction")],
            [*list(np.sqrt(actual[:3]) * 255), actual[3]],
            rtol=3e-5,
        )
    print(name, "Elapsed", round(time.monotonic() - start, 1), flush=True)


def metrics(data: np.ndarray) -> np.ndarray:
    """Calculate an average dB response, RMS by area, edge fraction and pooled gradient ratios."""

    def pooled(x: np.ndarray) -> np.ndarray:
        value = x.mean(axis=-2)
        decibels = (-10 * np.log10(x[..., 0])).mean(axis=-1)
        flat = 255 * np.sqrt(value[..., 1])
        edge = 255 * np.sqrt(value[..., 2])
        g10 = np.sqrt(value[..., 4] / value[..., 5:].mean(axis=-1))
        midpoint = np.sqrt(value[..., 4] / value[..., 8])
        return np.stack((decibels, flat, edge, 100 * value[..., 3], g10, midpoint), axis=-1)

    rng = np.random.default_rng(20261212)
    batches = [pooled(data)[None]]
    for _ in range(40):
        ids = rng.integers(0, len(data), (250, len(data)))
        batches.append(pooled(data[ids]))
    return np.concatenate(batches)


def report(names: list[str]) -> None:
    assert names[0] == "flux2"
    records = []
    print(
        "VAE, mode, native RMS, response dB, flat, edge, edge %, boundary/interior, boundary/midpoint"
    )
    for name in names:
        data = read(OUTPUT / f"{name}.json")
        if not records:
            reference = data
        assert all(data[k] == reference[k] for k in ("controls", "indices", "source", "white"))
        assert data["vae"] == name and data["replay_max"] < 1e-4
        scores = {mode: metrics(np.array(data["modes"][mode])) for mode in MODES}
        if not records:
            base = scores
        for mode in MODES:
            current = scores[mode]
            norm = np.mean(data["rms"]) if mode == "full" else 0.1
            print(name, mode, round(norm, 5), *np.round(current[0], 5).tolist())
            for key, table in (
                ("vs_flux2", base[mode]),
                ("vs_white", scores["white"]),
                ("vs_swapped", scores["swapped"]),
            ):
                relative = current - table
                low, high = np.quantile(relative[1:], [0.025, 0.975], axis=0)
                for j, metric in enumerate(["db", "flat", "edge", "edge_pct", "g10", "midpoint"]):
                    records.append(
                        dict(
                            name=name,
                            mode=mode,
                            metric=metric,
                            value=current[0, j],
                            reference=key,
                            delta=relative[0, j],
                            low=low[j],
                            high=high[j],
                        )
                    )
    with (OUTPUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        report(args.models)
    else:
        for model_name in args.models:
            measure(model_name, args.smoke)
