"""Measure sensitivity of paired Axis patch_fid differences to omissions of whole photographs."""

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from stdev.benchmark.fid import FIDEvaluator, FIDReference, split_into_patches
from stdev.benchmark.image_quality import FID_PATCH_SIZE
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_CACHE_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
    RESEARCH_OUTPUTS_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
from fidelity import SOURCE, image_folder

SUITE = "axis_v1_1k_flux2_2x"
CACHE = BENCHMARK_CACHE_DIRECTORY / SUITE
REFERENCE = CACHE / "patch_fid_stats_1000.pt"
DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "patch_effect"
SAMPLES = 1000
DIMENSION = 2048
TILES = (1024 // FID_PATCH_SIZE) ** 2
GROUPS = 20
SEED = 12345


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def steps_root(name: str, minute: int) -> Path:
    folder = "benchmark" if minute == 120 else f"benchmark_{minute:02d}"
    return RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / "steppe" / name / folder


class FeatureRecorder:
    """Record the exact Inception patch vectors of a standard quality pass without changing them."""

    def __init__(self, metric: FIDEvaluator) -> None:
        self.parts = []
        self.hook = metric.metrics[FID_PATCH_SIZE].inception.register_forward_hook(self.save)

    def save(self, layer: torch.nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        """Observe [B×16,2048] patch features and retain their original order and precision."""
        self.parts.append(output.detach().reshape(-1, DIMENSION).cpu())

    def finish(self, count: int, path: Path) -> None:
        self.hook.remove()
        features = torch.cat(self.parts).view(count, TILES, DIMENSION).contiguous()
        assert features.dtype == torch.float32 and features.isfinite().all()
        self.parts.clear()
        save(path, features)


def save(path: Path, features: torch.Tensor) -> None:
    """Write [N,16,2048] float32 features in Axis image order with a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, features.numpy())
    temporary.replace(path)


def network(device: str) -> torch.nn.Module:
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    assert REFERENCE.exists()
    evaluator = FIDEvaluator(
        [
            FIDReference(
                name="patch_fid",
                image_dir=str(SOURCE),
                stats_path=str(REFERENCE),
                patch_size=FID_PATCH_SIZE,
            )
        ],
        image_size=1024,
        device=device,
    )
    return evaluator.metrics[FID_PATCH_SIZE].inception.eval()


@torch.no_grad()
def extract(name: str, device: str, retime: bool) -> None:
    """Replay the quantized VAE roundtrip or collect original patch activations."""
    import frequency
    from noise import model_for

    assert device == "cuda" or name == "original"
    start = time.monotonic()
    rgb = np.load(CACHE / "rgb.npy", mmap_mode="c")
    assert rgb.dtype == np.uint8 and rgb.shape == (1000, 1024, 1024, 3)
    if name != "original":
        model = model_for(name, device)
        benchmark = image_folder(name).parent
        record = json.loads((benchmark / "per_image.json").read_text())
        assert record["sample_names"] == [f"{i:04d}" for i in range(SAMPLES)]
        exact = []
    inception = network(device)
    if device == "cpu":
        inception.to(memory_format=torch.channels_last)
    chunks = []
    frequency_rows = []
    batch = 16 if name == "original" and device == "cuda" else 4
    for first in range(0, SAMPLES, batch):
        pixels = torch.from_numpy(rgb[first : first + batch]).to(device).permute(0, 3, 1, 2)
        if name == "original":
            pixels = pixels.contiguous()
        else:
            source = pixels.float() / 255
            decoded = model.decode(model.encode(source).float()).clamp(0, 1)
            pixels = decoded.mul(255).round().to(torch.uint8)
            errors = (source.double() - (pixels.float() / 255).double()).square().mean((1, 2, 3))
            exact.extend((-10 * errors.clamp_min(1e-12).log10()).tolist())
            frequency_rows.append(frequency.statistics(pixels.float() / 255, source))
        patches = split_into_patches(pixels, FID_PATCH_SIZE)
        chunks.append(inception(patches).reshape(len(pixels), TILES, DIMENSION).cpu())
    features = torch.cat(chunks)
    assert features.shape == (SAMPLES, TILES, DIMENSION) and features.isfinite().all()
    if name == "original":
        original = original_statistics()
        computed = moments(features)
        print(
            "Real feature replay, maximum absolute mean and covariance differences",
            *(float((x - y).abs().max()) for x, y in zip(original, computed, strict=True)),
            flush=True,
        )
        for x, y in zip(original, computed, strict=True):
            torch.testing.assert_close(x, y, rtol=0.0005, atol=0.00005)
    else:
        largest = float(np.max(np.abs(np.asarray(record["psnr"]) - exact)))
        print(name, "PSNR replay maximum difference", largest, flush=True)
        assert largest < 1e-5
        frequency.save(DESTINATION / f"{name}_frequency.npy", frequency_rows)
    output = DESTINATION / f"{name}.npy"
    save(output, features)
    if retime and name != "original":
        sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "benchmarks"))
        from vae_roundtrip import measure_speed

        del inception
        torch.cuda.empty_cache()
        timings = [measure_speed(model) for _ in range(3)]
        (DESTINATION / f"{name}_timings.json").write_text(json.dumps(timings, indent=2))
        for mode in ("encode", "decode"):
            print(name, mode, [round(item[mode]["latency_ms_mean"], 4) for item in timings])
    print(output, round(time.monotonic() - start, 1), flush=True)


def original_statistics() -> tuple[torch.Tensor, torch.Tensor]:
    """Get FP64 reference [2048] feature means and [2048,2048] unbiased covariance."""
    record = torch.load(REFERENCE, map_location="cpu", weights_only=True)
    count = int(record["real_features_num_samples"])
    assert count == SAMPLES * TILES
    return statistics(count, record["real_features_sum"], record["real_features_cov_sum"])


def statistics(
    count: int, total: torch.Tensor, squares: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """From N rows reduced to [D] sums and [D,D] product sums, get mean and sample covariance."""
    center = total / count
    return center, (squares - count * torch.outer(center, center)) / (count - 1)


def moments(batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP64 [D] and [D,D] estimators from [N,16,D] FP32 features."""
    flat = batch.flatten(0, 1).double()
    return statistics(len(flat), flat.sum(0), flat.T @ flat)


def omitted(
    features: torch.Tensor, groups: np.ndarray, reference: bool
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Sum held-out parts in [N,16,D] for each group so each covariance uses N−N/20 whole images."""
    flat = features.flatten(0, 1).double()
    n = len(flat)
    total = flat.sum(0)
    squares = flat.T @ flat
    yield original_statistics() if reference else statistics(n, total, squares)
    for indices in groups:
        rows = features[indices].flatten(0, 1).double()
        yield statistics(n - len(rows), total - rows.sum(0), squares - rows.T @ rows)


def distance(
    real: tuple[torch.Tensor, torch.Tensor], generated: tuple[torch.Tensor, torch.Tensor]
) -> float:
    """FID from paired [D] means and [D,D] PSD matrices, evaluated with a symmetric eigenproblem."""
    center_a, a = real
    center_b, b = generated
    lower, info = torch.linalg.cholesky_ex(a)
    if int(info):
        eigenvalues, eigenvectors = torch.linalg.eigh(a)
        assert eigenvalues.min() >= -1e-8
        lower = eigenvectors * eigenvalues.clamp_min(0).sqrt()
    product = lower.T @ (b @ lower)
    terms = torch.linalg.eigvalsh(product)
    assert terms.min() > -1e-8
    return float(
        (center_a - center_b).square().sum()
        + a.trace()
        + b.trace()
        - 2 * terms.clamp_min(0).sqrt().sum()
    )


def score(name: str, minute: int, evaluation: Path | None = None) -> dict:
    start = time.monotonic()
    reference = DESTINATION / "original.npy"
    if minute:
        evaluation = evaluation or steps_root(name, minute)
        source = evaluation / "patch_features.npy"
    else:
        evaluation = image_folder(name).parent
        source = DESTINATION / f"{name}.npy"
    official = json.loads((evaluation / "metrics.json").read_text())["quality"]["patch_fid"]
    groups = np.random.default_rng(SEED).permutation(SAMPLES).reshape(GROUPS, -1)
    records = dict(
        name=name,
        minute=minute,
        reference=digest(reference),
        source=digest(source),
        seed=SEED,
        indices=groups.tolist(),
        official=official,
    )
    result = DESTINATION / f"{name}_{minute}.json"
    if result.exists():
        previous = json.loads(result.read_text())
        if "replay" in previous and all(previous.get(k) == v for k, v in records.items()):
            return previous
    images = [torch.from_numpy(np.load(p, mmap_mode="c")) for p in (reference, source)]
    assert all(v.shape == (SAMPLES, TILES, DIMENSION) for v in images)
    estimates = []
    for real, fake in zip(
        omitted(images[0], groups, True), omitted(images[1], groups, False), strict=True
    ):
        estimates.append(distance(real, fake))
        if len(estimates) == 1:
            print(name, official, estimates[0], flush=True)
            assert abs(estimates[0] - official) < 1e-5
            replay = distance(moments(images[0]), fake)
            records.update(replay=replay)
            print("Absolute reference replay change", abs(replay - official), flush=True)
            assert abs(replay - official) < 5e-5
    records.update(full=estimates[0], removed=estimates[1:], seconds=time.monotonic() - start)
    result.write_text(json.dumps(records, indent=2, allow_nan=False))
    return records


def compare(first: dict, second: dict) -> None:
    assert all(first[key] == second[key] for key in ["minute", "indices", "reference"])
    gap = second["full"] - first["full"]
    changes = np.array(second["removed"]) - first["removed"]
    assert len(changes) == GROUPS
    se = changes.std(ddof=0) * np.sqrt(GROUPS - 1)
    print(
        second["name"],
        "minus",
        first["name"],
        "difference, jackknife SE, range, lower count",
        *(round(x, 6) for x in [gap, se, changes.min(), changes.max()]),
        int((changes < 0).sum()),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--minute", choices=(0, 30, 60, 90, 120), type=int, default=0)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--retime", action="store_true")
    args = parser.parse_args()
    if args.extract:
        assert not args.minute
        for model in args.models:
            extract(model, "cpu" if args.cpu else "cuda", args.retime)
    else:
        rows = [score(name, args.minute) for name in args.models]
        for index, row in enumerate(rows):
            for other in rows[index + 1 :]:
                compare(row, other)


if __name__ == "__main__":
    main()
