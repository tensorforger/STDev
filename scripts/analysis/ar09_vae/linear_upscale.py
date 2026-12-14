"""Measure how much of 2× upscaling a local linear predictor can solve in a frozen latent space."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_CACHE_DIRECTORY,
    MODELS_DIRECTORY,
    RESEARCH_DIRECTORY,
)

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar09_vae" / "steppe"))
sys.path.insert(0, str(Path(__file__).parent))
from noise import encode, model_for
from protocol import EXCLUDED, TRAIN_PIXELS, Experiment, file_digest, scales, write_json

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "linear_upscale"
COUNT = 128
LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)
RIDGE = 1e-5


def indices(count: int) -> np.ndarray:
    return ((np.arange(COUNT) + 0.5) * count / COUNT).astype(int)


def pixels(evaluation: bool, side: int) -> torch.Tensor:
    """Load [128,3,S,S] RGB bytes in the original order at full resolution or center-cropped."""
    left = (1024 - side) // 2
    region = slice(left, left + side)
    if evaluation:
        rgb = np.load(BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r")
        result = rgb[indices(1000), region, region]
    else:
        shards = [np.load(p, mmap_mode="r") for p in sorted(TRAIN_PIXELS.glob("*.npy"))]
        ends = np.cumsum([len(shard) for shard in shards])
        assert ends[-1] == 49691 and min(EXCLUDED) >= 20000
        rows = []
        for sample in indices(20000):
            shard = ends.searchsorted(sample, side="right")
            row = sample - (ends[shard - 1] if shard else 0)
            rows.append(shards[shard][row, region, region])
        result = np.stack(rows)
    assert result.dtype == np.uint8 and result.shape == (COUNT, side, side, 3)
    return torch.from_numpy(result).permute(0, 3, 1, 2)


def downsample(batch: torch.Tensor) -> torch.Tensor:
    """Match the Steppe RGB byte resize, [B,3,S,S] to [B,3,S/2,S/2]."""
    side = batch.shape[2] // 2
    low = np.stack(
        [
            cv2.resize(im, (side, side), interpolation=cv2.INTER_LINEAR)
            for im in batch.permute(0, 2, 3, 1).numpy()
        ]
    )
    return torch.from_numpy(low).permute(0, 3, 1, 2)


def paired_codes(
    experiment: Experiment | None,
    model: torch.nn.Module | None,
    batch: torch.Tensor,
    evaluation: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get full or cropped HR/LR posterior means [128,32,S/8,S/8], [128,32,S/16,S/16] from [128,3,S,S] bytes."""
    if model is None:
        assert experiment is not None
        high, low = experiment.maps(evaluation=evaluation)
        rows = indices(len(high))
        return torch.from_numpy(high[rows]).float(), torch.from_numpy(low[rows]).float()

    def posterior(rgb: torch.Tensor) -> torch.Tensor:
        """CPU float32 posterior means [128,32,H/8,W/8] for uint8 RGB [128,3,H,W]."""
        return torch.cat([encode(model, group.float() / 255).float() for group in rgb.split(4)])

    return posterior(batch), posterior(downsample(batch))


def tile(array: torch.Tensor, size: int) -> torch.Tensor:
    """Represent [N,C,H,W] as one fp64 row per non-overlapping tile [N×H×W/s²,C×s²]."""
    return functional.pixel_unshuffle(array, size).movedim(1, -1).flatten(0, 2).double()


def design(source: torch.Tensor) -> torch.Tensor:
    """Expand LR codes [N,32,h,w] into replicate-padded 3×3 patches [N×h×w,288]."""
    padded = functional.pad(source, (1, 1, 1, 1), mode="replicate")
    return (
        padded.unfold(2, 3, 1).unfold(3, 3, 1).permute(0, 2, 3, 1, 4, 5).reshape(-1, 288).double()
    )


def residual(target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Subtract bilinear LR [N,32,h,w] from HR [N,32,2h,2w] to get [N,32,2h,2w]."""
    return target - functional.interpolate(
        source, scale_factor=2, mode="bilinear", align_corners=False
    )


def fit(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit affine [N,K] to [N,D] with slope [K,D] and intercept [D], using relative ridge."""
    xmean, ymean = x.mean(0), y.mean(0)
    centered = x - xmean
    scatter = centered.T @ centered
    weight = torch.linalg.solve(scatter + RIDGE * scatter.diag().diag(), centered.T @ (y - ymean))
    return weight, ymean - xmean @ weight


def velocity(
    training: torch.Tensor, error: torch.Tensor, target: torch.Tensor
) -> dict[str, list[float]]:
    """
    Training residuals after linear prediction [M,128], validation residuals after
    prediction [N,128] and validation flow targets [N,128] in training-standardized
    units. Return per-photo velocity MSE averaged analytically over independent noise.
    """
    covariance = training.T @ training / len(training)
    values, vectors = torch.linalg.eigh(covariance)
    assert values.min() >= -1e-9 and values.max() > 0
    values = values.clamp_min(0)
    projected = (error @ vectors).square().view(COUNT, -1, 128).mean(1)
    target_power = target.square().view(COUNT, -1).mean(1)
    output = {}
    for sigma in LEVELS:
        alpha = 1 - sigma
        normal = alpha**2 * values + sigma**2
        expected = ((sigma**2 * projected + alpha**2 * values.square()) / normal.square()).mean(1)
        reference = (sigma**2 * target_power + alpha**2) / (alpha**2 + sigma**2) ** 2
        output[f"linear_{sigma}"] = expected.tolist()
        output[f"isotropic_{sigma}"] = reference.tolist()
    return output


def photo_mean(x: torch.Tensor) -> torch.Tensor:
    """Average [128×tiles,D] over tiles and D to a vector [128] in photo order."""
    return x.reshape(COUNT, -1).mean(1)


def analyze(
    training: tuple[torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor],
    pixels_train: torch.Tensor,
    pixels_test: torch.Tensor,
    spread: torch.Tensor,
    scale: torch.Tensor,
) -> dict:
    """
    HR/LR code pairs [128,32,2h,2w] / [128,32,h,w] with RGB [128,3,16h,16w]
    in bytes. Use training-only HR and residual deviations [1,32,1,1].
    Return per-image prediction errors and velocity baselines, no decoder.
    """
    high, low = training
    target, source = test
    assert high.shape == target.shape and low.shape == source.shape
    x, query = design(low), design(source)
    raw = residual(target, source)
    y, truth = tile(residual(high, low) / scale, 2), tile(raw / scale, 2)
    assert x.shape == query.shape == (len(y), 288) and truth.shape == y.shape == (len(x), 128)
    ratio = (scale / spread).flatten().repeat_interleave(4).double()
    torch.testing.assert_close(tile(raw / spread, 2), truth * ratio, atol=1e-5, rtol=1e-5)
    result = dict(
        bilinear=photo_mean(truth.square()).tolist(),
        bilinear_hr=photo_mean((truth * ratio).square()).tolist(),
        target=photo_mean(
            tile((target - high.mean((0, 2, 3), keepdim=True)) / spread, 2).square()
        ).tolist(),
    )
    weight, bias = fit(x, y)
    error = truth - (query @ weight + bias)
    result.update(
        local=photo_mean(error.square()).tolist(),
        local_hr=photo_mean((error * ratio).square()).tolist(),
        **velocity(y - (x @ weight + bias), error, truth),
    )
    del truth, error, y
    train_rgb = tile(pixels_train, 16) / 255
    weight, bias = fit(x, train_rgb)
    del train_rgb
    rgb = (query @ weight + bias).clamp(0, 1)
    delta = rgb - tile(pixels_test, 16) / 255
    result.update(rgb_psnr=(-10 * photo_mean(delta.square()).log10()).tolist())
    return result


@torch.inference_mode()
def measure(name: str, side: int) -> dict:
    experiment = None if name == "kvae" and side == 256 else Experiment(name, False)
    start = time.monotonic()
    cv2.setNumThreads(1)
    path = OUTPUT / str(side) / f"{name}.json"
    training = pixels(False, side)
    test = pixels(True, side)
    fingerprints = [
        hashlib.sha256(x.permute(0, 2, 3, 1).contiguous().numpy()).hexdigest()
        for x in (training, test)
    ]
    identity = dict(
        name=name,
        side=side,
        count=COUNT,
        ridge=RIDGE,
        rgb=fingerprints,
        levels=LEVELS,
        train=indices(20000).tolist(),
        axis=indices(1000).tolist(),
    )
    if side == 1024:
        assert experiment is not None
        stats = experiment.statistics()
        identity["weights"] = stats["identity"]["weights"]
        _, spread, scale = scales(stats, "cpu")
        model = None
    else:
        if experiment is None:
            identity["weights"] = file_digest(
                MODELS_DIRECTORY / "KVAE-2D-3.0" / "model.safetensors"
            )
        else:
            identity["weights"] = experiment.identity()["weights"]
        model = model_for(name, "cpu").eval()
        network = model.model if name in ("flux2", "kvae") else model
        network.to(memory_format=torch.channels_last)
    pairs = paired_codes(experiment, model, training, False)
    checks = paired_codes(experiment, model, test, True)
    if model is not None:
        spread, scale = [
            item.std((0, 2, 3), correction=0, keepdim=True) for item in (pairs[0], residual(*pairs))
        ]
    assert min(spread.min(), scale.min()) > 0
    results = analyze(pairs, checks, training, test, spread, scale)
    record = dict(**identity, metrics=results, seconds=time.monotonic() - start)
    write_json(path, record)
    return record


def summary(record: dict) -> dict:
    values = {key: float(np.mean(entries)) for key, entries in record["metrics"].items()}
    assert len(record["axis"]) == COUNT and all(np.isfinite(v) and v > 0 for v in values.values())
    return dict(
        name=record["name"],
        bilinear_hr_mse=values["bilinear_hr"],
        local_hr_mse=values["local_hr"],
        local_hr_r2=1 - values["local_hr"] / values["target"],
        reduction=1 - values["local"] / values["bilinear"],
        rgb_psnr=values["rgb_psnr"],
        **{f"ratio_{s}": values[f"linear_{s}"] / values[f"isotropic_{s}"] for s in LEVELS},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    side = 1024 if args.full else 256
    reports = []
    for name in args.models:
        if args.report_only:
            record = json.loads((OUTPUT / str(side) / f"{name}.json").read_text())
        else:
            record = measure(name, side)
        assert record["side"] == side and record["name"] == name
        if reports:
            assert reports[0]["rgb"] == record["rgb"]
        reports.append(record)
        row = summary(record)
        if len(reports) == 1:
            print(*row.keys())
        print(name, *(round(value, 5) for key, value in row.items() if key != "name"), flush=True)
    if args.report_only:
        with (OUTPUT / f"results_{side}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary(reports[0])))
            writer.writeheader()
            writer.writerows(map(summary, reports))


if __name__ == "__main__":
    main()
