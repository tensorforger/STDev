"""Cache clean 4KLSDB training pairs and the canonical Axis inputs independently per VAE."""

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as distributed
from torch.nn import functional

from stdev.benchmark.image_quality import ImageBenchmarkSet

sys.path.insert(0, str(Path(__file__).parent))
from protocol import ENCODE_BATCH, SUITE, TRAIN_PIXELS, Experiment, get_vae, scales, write_json


def training_pairs(count: int, first: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield matching [B,H,W,3] uint8 RGB pairs at 1024² and 512² from the ordered memory maps."""
    assert count % ENCODE_BATCH == first % ENCODE_BATCH == 0 and 0 <= first < count
    shards = [np.load(path, mmap_mode="r") for path in sorted(TRAIN_PIXELS.glob("*.npy"))]
    ends = np.cumsum([len(shard) for shard in shards])
    assert ends[-1] == 49691 and count <= ends[-1]

    def prepare(start: int) -> tuple[np.ndarray, np.ndarray]:
        """Get one contiguous batch of uint8 pairs even at a shard boundary."""
        high = np.empty((ENCODE_BATCH, 1024, 1024, 3), dtype=np.uint8)
        low = np.empty((ENCODE_BATCH, 512, 512, 3), dtype=np.uint8)
        for offset in range(ENCODE_BATCH):
            index = start + offset
            shard = ends.searchsorted(index, side="right")
            row = index - (ends[shard - 1] if shard else 0)
            high[offset] = shards[shard][row]
            cv2.resize(high[offset], (512, 512), dst=low[offset], interpolation=cv2.INTER_LINEAR)
        return high, low

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare, first)
        for start in range(first, count, ENCODE_BATCH):
            result = future.result()
            if start + ENCODE_BATCH < count:
                future = pool.submit(prepare, start + ENCODE_BATCH)
            yield result


def rgb(pixels: np.ndarray) -> torch.Tensor:
    """[B,H,W,3] uint8 RGB to [B,3,H,W] float32 CUDA in [0,1]."""
    return torch.from_numpy(pixels).cuda().permute(0, 3, 1, 2).float() / 255.0


def encode(vae: torch.nn.Module, pixels: torch.Tensor) -> torch.Tensor:
    """[B,3,H,W] RGB in [0,1] to [B,32,H/8,W/8] wrapper posterior means."""
    batch, _, height, width = pixels.shape
    result = vae.encode(pixels)[:, :, 0].float()
    assert result.shape == (batch, 32, height // 8, width // 8)
    return result


class Moments:
    """Pool within-batch and between-batch variation with one weight per training image."""

    def __init__(self, device: str) -> None:
        self.totals = torch.zeros((2, 32), device=device, dtype=torch.float64)
        self.count = 0

    def add(self, batch: torch.Tensor) -> None:
        """Accumulate the 32 channel moments of [B,32,H,W] raw means or differences."""
        variance, center = torch.var_mean(batch.float(), dim=(0, 2, 3), correction=0)
        self.totals[0] += len(batch) * center.double()
        self.totals[1] += len(batch) * (variance.double() + center.double().square())
        self.count += len(batch)

    def estimate(self) -> tuple[list[float], list[float]]:
        center, second = (self.totals / self.count).cpu()
        return center.tolist(), (second - center.square()).sqrt().tolist()


def assigned(count: int, rank: int, world: int) -> tuple[int, int]:
    """Assign whole encoding batches to each writer, including counts smaller than the worker pool."""
    assert count % ENCODE_BATCH == 0 and 0 <= rank < world
    batches = count // ENCODE_BATCH
    return (batches * rank // world) * ENCODE_BATCH, (batches * (rank + 1) // world) * ENCODE_BATCH


def synchronize() -> None:
    if distributed.is_initialized():
        distributed.barrier()


def writer_maps(
    experiments: list[Experiment], evaluation: bool, rank: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """One header per file, followed by concurrent writing to non-overlapping rows."""
    if rank == 0:
        for experiment in experiments:
            experiment.maps(evaluation, "w+")
    synchronize()
    return {experiment.name: experiment.maps(evaluation, "r+") for experiment in experiments}


def flush(arrays: dict[str, tuple[np.ndarray, np.ndarray]], rank: int) -> None:
    synchronize()
    if rank == 0:
        for target, source in arrays.values():
            target.flush()
            source.flush()
    synchronize()


def combine(moments: Moments, count: int) -> None:
    """Combine double-precision sums and counts before computing population statistics."""
    values = torch.cat(
        (moments.totals.flatten().cpu(), torch.tensor([moments.count], dtype=torch.float64))
    )
    if distributed.is_initialized():
        distributed.all_reduce(values)
    moments.count = int(values[-1].item())
    moments.totals = values[:-1].reshape(2, 32)
    assert moments.count == count


def ordered_digest(batches: list[bytes], count: int, world: int) -> str:
    """Identify the ordered training pixels independently of the number of GPU writers."""
    if distributed.is_initialized():
        pieces = [None] * world
        distributed.all_gather_object(pieces, b"".join(batches))
        data = b"".join(pieces)
    else:
        data = b"".join(batches)
    assert len(data) == 32 * count // ENCODE_BATCH
    return hashlib.sha256(data).hexdigest()


def prepare_training(
    experiments: list[Experiment], models: dict[str, torch.nn.Module], rank: int, world: int
) -> dict[str, dict]:
    count = experiments[0].samples
    start_row, stop_row = assigned(count, rank, world)
    arrays = writer_maps(experiments, False, rank)
    moments = {name: [Moments("cuda") for _ in range(3)] for name in models}
    digests = []
    synchronize()
    start = time.monotonic()
    for batch, (high, low) in enumerate(training_pairs(stop_row, start_row)):
        digest = hashlib.sha256(high)
        digest.update(low)
        digests.append(digest.digest())
        begin = start_row + batch * ENCODE_BATCH
        end = begin + ENCODE_BATCH
        large, small = rgb(high), rgb(low)
        for name, vae in models.items():
            latents_high = encode(vae, large).half()
            latents_low = encode(vae, small).half()
            high_moments, low_moments, differences = moments[name]
            high_moments.add(latents_high)
            low_moments.add(latents_low)
            interpolated = functional.interpolate(
                latents_low.float(), scale_factor=2, mode="bilinear", align_corners=False
            )
            differences.add(latents_high.float() - interpolated)
            target, source = arrays[name]
            target[begin:end] = latents_high.cpu().numpy()
            source[begin:end] = latents_low.cpu().numpy()
        if (end - start_row) % 1000 == 0 or end == stop_row:
            rate = (end - start_row) / (time.monotonic() - start)
            print(
                f"Rank {rank} encoded {end - start_row} pairs with {len(models)} VAEs, {rate:.2f} pairs/s",
                flush=True,
            )
    flush(arrays, rank)
    seconds = time.monotonic() - start
    training_pixels = ordered_digest(digests, count, world)
    records = {}
    for name, (high_moments, low_moments, differences) in moments.items():
        for item in (high_moments, low_moments, differences):
            combine(item, count)
        mean, std = high_moments.estimate()
        low_mean, low_std = low_moments.estimate()
        residual_mean, residual_std = differences.estimate()
        record = dict(
            mean=mean,
            std=std,
            low_mean=low_mean,
            low_std=low_std,
            residual_mean=residual_mean,
            residual_std=residual_std,
            training_pixels=training_pixels,
            training_encoding_seconds=seconds,
            encoding_workers=world,
            encoded_together=list(models),
        )
        scales(record, "cpu")
        records[name] = record
    return records


def prepare_evaluation(
    experiments: list[Experiment], models: dict[str, torch.nn.Module], rank: int, world: int
) -> dict[str, dict]:
    count = experiments[0].evaluation_samples
    start_row, stop_row = assigned(count, rank, world)
    dataset = ImageBenchmarkSet(SUITE.dataset_directory, (), count)
    arrays = writer_maps(experiments, True, rank)
    reference = {}
    if "flux2" in models:
        reference = {
            key: torch.load(
                SUITE.dataset_directory / f"{key}.pt",
                weights_only=True,
                map_location="cpu",
                mmap=True,
            )
            for key in ("latents_hr", "latents")
        }
    squared_deltas = torch.zeros(2, dtype=torch.float64)
    synchronize()
    start = time.monotonic()
    for begin in range(start_row, stop_row, ENCODE_BATCH):
        end = begin + ENCODE_BATCH
        names = dataset.sample_names[begin:end]
        for index, (directory, key) in enumerate(
            (
                (dataset.ground_truth_directory, "latents_hr"),
                (dataset.low_resolution_directory, "latents"),
            )
        ):
            pixels = dataset.load_pixels(directory, names)
            for name, vae in models.items():
                codes = encode(vae, pixels).cpu()
                assert torch.isfinite(codes).all()
                arrays[name][index][begin:end] = codes.numpy()
                if name == "flux2":
                    squared_deltas[0] += (codes - reference[key][begin:end]).square().mean().item()
                    squared_deltas[1] += 1
    flush(arrays, rank)
    seconds = time.monotonic() - start
    records = {name: dict(axis_encoding_seconds=seconds) for name in models}
    if reference:
        if distributed.is_initialized():
            distributed.all_reduce(squared_deltas)
        assert squared_deltas[1] == 2 * count // ENCODE_BATCH
        mse = float(squared_deltas[0] / squared_deltas[1])
        assert mse < 1e-4, mse
        records["flux2"]["axis_canonical_mse"] = mse
    print(f"Rank {rank}", records, flush=True)
    return records


@torch.no_grad()
def cache(experiments: list[Experiment], rank: int, world: int) -> None:
    cv2.setNumThreads(1)
    pending = []
    for experiment in experiments:
        statistics = experiment.training / "statistics.json"
        if statistics.exists():
            experiment.statistics()
            files = [
                folder / f"{size}.npy"
                for folder in (experiment.training, experiment.evaluation)
                for size in (512, 1024)
            ]
            if not all(path.is_file() for path in files):
                pending.append(experiment)
                continue
            experiment.maps(evaluation=True)
            experiment.maps(evaluation=False)
            print(f"Verified existing cache for {experiment.name}", flush=True)
        else:
            pending.append(experiment)
    if not pending:
        return
    signatures = {e.name: e.identity() for e in pending}
    models = {e.name: get_vae(e.name).eval().requires_grad_(False) for e in pending}
    synchronize()
    if rank == 0:
        for experiment in pending:
            statistics = experiment.training / "statistics.json"
            if statistics.exists():
                statistics.replace(statistics.with_suffix(".previous.json"))
    synchronize()
    stats = prepare_training(pending, models, rank, world)
    axis = prepare_evaluation(pending, models, rank, world)
    if rank == 0:
        for experiment in pending:
            name = experiment.name
            record = stats[name]
            record.update(axis[name])
            record.update(
                identity=signatures[name], peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20
            )
            statistics = experiment.training / "statistics.json"
            previous = statistics.with_suffix(".previous.json")
            if previous.exists():
                old = json.loads(previous.read_text())
                assert old["identity"] == record["identity"]
                assert old["training_pixels"] == record["training_pixels"]
                for key in ("mean", "std", "low_mean", "low_std", "residual_mean", "residual_std"):
                    np.testing.assert_allclose(record[key], old[key], rtol=1e-8, atol=1e-10)
                write_json(statistics.with_suffix(".rebuilt.json"), record)
                previous.replace(statistics)
            else:
                write_json(statistics, record)
            print(name, record["training_pixels"], record["peak_vram_mb"], flush=True)
    synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--rendezvous", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert len(set(args.models)) == len(args.models) and 1 <= args.world <= 4
    if args.world > 1:
        assert args.rendezvous is not None
        distributed.init_process_group(
            "gloo",
            init_method=args.rendezvous.resolve().as_uri(),
            rank=args.rank,
            world_size=args.world,
            timeout=timedelta(minutes=30),
        )
    try:
        cache([Experiment(name, args.smoke) for name in args.models], args.rank, args.world)
    finally:
        if distributed.is_initialized():
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
