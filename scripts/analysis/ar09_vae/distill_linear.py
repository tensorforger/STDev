"""Closed-form preview controls on the same 0133 distillation images as the trained decoders."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from stdev.benchmark.profiling import measure_latency
from stdev.paths import TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, ROOT, verify
from distill_preview import BATCH, CACHE, STAGES, area_error, positions
from response_controls import digest, read, write_json

TRAIN = TRAINING_DATA_DIRECTORY / "ar09_distill_0133"
OUTPUT = ROOT / "linear"
SEED = 380006
TOKENS = 64
RIDGE = 1e-4
SIZES = (1, 3)
DOWNSCALES = (1, 2, 4)


def sample(shard: int, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Select 64 random 3×3 latent neighborhoods and corresponding RGB 8×8 tiles per image."""
    folder = TRAIN / f"{shard:03d}"
    codes = np.load(folder / f"{mode}_codes.npy", mmap_mode="c")
    colors = np.load(folder / f"{mode}_rgb.npy", mmap_mode="c")
    rng = np.random.default_rng(SEED + shard)
    index = np.repeat(np.arange(len(codes)), TOKENS)
    row, col = rng.integers(1, 127, size=(2, len(index), 1, 1))
    offset = np.arange(-1, 2)
    raw = codes[index[:, None, None], row + offset[:, None], col + offset]
    offset = np.arange(8)
    tiles = colors[index[:, None, None], 8 * row + offset[:, None], 8 * col + offset]
    return (
        torch.from_numpy(raw).permute(0, 3, 1, 2).double(),
        torch.from_numpy(tiles).permute(0, 3, 1, 2).double() / 255,
    )


@torch.no_grad()
def fit(smoke: bool) -> None:
    """Fit one affine least-squares decoder for each spatial radius without using the test sets."""
    start = time.monotonic()
    info = read(TRAIN / "manifest.json")
    assert info["source"]["rows"] == 2048 and info["source"]["shard"] == 32
    assert digest(TRAIN / "manifest.json") == read(ROOT / "cache" / "summary.json")["cache_sha"]
    statistics = {
        side: torch.zeros((32 * side**2 + 1 + 192,) * 2, dtype=torch.float64) for side in SIZES
    }
    for shard in range(1 if smoke else 64):
        for mode in ("real", "generated"):
            raw, tiles = sample(shard, mode)
            for side in SIZES:
                begin = (3 - side) // 2
                x = raw[:, :, begin : begin + side, begin : begin + side].flatten(1)
                matrix = torch.cat((x, torch.ones_like(x[:, :1]), tiles.flatten(1)), 1)
                statistics[side].addmm_(matrix.T, matrix)
    if not smoke:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    for side, stats in statistics.items():
        observations = int(stats[-193, -193])
        assert observations == (1 if smoke else 64) * 2 * 32 * TOKENS
        stats /= observations
        xx = stats[:-192, :-192]
        xy = stats[:-192, -192:]
        penalty = torch.eye(len(xx), dtype=xx.dtype) * RIDGE
        penalty[-1, -1] = 0
        coefficient = torch.linalg.solve(xx + penalty, xy)
        mse = (
            (stats[-192:, -192:] - 2 * xy.T @ coefficient + coefficient.T @ xx @ coefficient)
            .diagonal()
            .mean()
        )
        assert 0 < mse < 0.03
        weight = coefficient[:-1].T.contiguous().view(192, 32, side, side).float()
        bias = coefficient[-1].float()
        raw, _ = sample(0, "real")
        predicted = functional.conv2d(raw[:16].float(), weight, bias)
        middle = predicted.shape[-1] // 2
        assembled = (raw[:16, :, 1:2, 1:2] if side == 1 else raw[:16]).flatten(1)
        expected = assembled @ coefficient[:-1] + coefficient[-1]
        torch.testing.assert_close(
            predicted[:, :, middle, middle],
            expected.float(),
            atol=2e-6,
            rtol=1e-5,
        )
        coarse = thumbnail_weights(weight, bias, 4)
        reference = functional.avg_pool2d(
            functional.pixel_shuffle(functional.conv2d(raw[:16].float(), weight, bias), 8), 4
        )
        actual = functional.pixel_shuffle(functional.conv2d(raw[:16].float(), *coarse), 2)
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)
        metrics = dict(
            kernel=side,
            parameters=coefficient.numel(),
            tokens=observations,
            fit_rmse=(float(mse) ** 0.5) * 255,
            seed=SEED,
            ridge=RIDGE,
            cache=digest(TRAIN / "manifest.json"),
            seconds=time.monotonic() - start,
        )
        print(metrics, flush=True)
        if not smoke:
            torch.save(dict(weight=weight, bias=bias, metadata=metrics), OUTPUT / f"{side}.pt")
            write_json(OUTPUT / f"{side}_fit.json", metrics)


def thumbnail_weights(
    weight: torch.Tensor, bias: torch.Tensor, factor: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold a box average into [192,32,k,k] filters and [192] biases before pixel shuffle."""
    if factor == 1:
        return weight, bias
    side = 8 // factor
    size = weight.shape[2]
    packed = weight.view(3, side, factor, side, factor, 32, size, size).mean((2, 4))
    center = bias.view(3, side, factor, side, factor).mean((2, 4))
    return packed.reshape(3 * side**2, 32, size, size), center.flatten()


@torch.no_grad()
def evaluate(smoke: bool) -> None:
    """Compare direct and downsampled previews with the teacher's box-filtered 1024² outputs."""
    meta = read(CACHE / "manifest.json")
    assert meta["teacher"] == verify(BASE) and meta["indices"] == positions()
    for kernel in SIZES:
        data = torch.load(OUTPUT / f"{kernel}.pt", map_location="cpu", weights_only=True)
        models = {}
        for factor in DOWNSCALES:
            weight, bias = thumbnail_weights(data["weight"], data["bias"], factor)
            layer = torch.nn.Sequential(
                torch.nn.Conv2d(32, len(bias), kernel, padding=kernel // 2),
                torch.nn.PixelShuffle(8 // factor),
            )
            layer[0].weight.copy_(weight)
            layer[0].bias.copy_(bias)
            models[factor] = layer.to(
                "cuda", torch.bfloat16, memory_format=torch.channels_last
            ).eval()
        results = {}
        times = {}
        for stage in STAGES[:1] if smoke else STAGES:
            latent, targets = [
                torch.from_numpy(np.load(CACHE / f"{stage:02d}_{name}.npy", mmap_mode="c"))
                for name in ("codes", "rgb")
            ]
            values = {str(scale): [] for scale in DOWNSCALES}
            values["direct"] = []
            for offset in range(0, BATCH if smoke else len(latent), BATCH):
                z = latent[offset : offset + BATCH].cuda().bfloat16()
                target = targets[offset : offset + BATCH].cuda().permute(0, 3, 1, 2).float()
                image = models[1](z).float().clamp(0, 1).mul(255).round()
                for factor in DOWNSCALES:
                    values[str(factor)].extend(area_error(image, target, factor))
                small = models[4](z).float().clamp(0, 1).mul(255).round()
                values["direct"].extend(area_error(small, functional.avg_pool2d(target, 4), 1))
                if offset == 0 and not smoke:
                    np.save(
                        OUTPUT / f"{kernel}_{stage:02d}_examples.npy",
                        image[:4].permute(0, 2, 3, 1).byte().cpu().numpy(),
                    )
                if offset == 0 and stage == 1:

                    def latency(decoder: torch.nn.Module, input_code: torch.Tensor) -> dict:
                        """Time one forward with the same FP32 [1,32,128,128] wrapper input as other models."""
                        return measure_latency(
                            lambda: decoder(input_code.bfloat16()).float(), 10, 50
                        )

                    for key, decoder in models.items():
                        times[str(key)] = latency(decoder, latent[:1].cuda())
            results[str(stage)] = values
        if not smoke:
            write_json(
                OUTPUT / f"{kernel}_scores.json",
                dict(stages=results, times=times, info=data["metadata"]),
            )
        print(
            kernel,
            times,
            {
                key: [round(float(np.mean(v)), 3) for v in group.values()]
                for key, group in results.items()
            },
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "evaluate"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.mode == "fit":
        fit(args.smoke)
    else:
        evaluate(args.smoke)


if __name__ == "__main__":
    main()
