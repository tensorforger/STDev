"""Fixed evaluation draws and cooperative use of the production encoder device."""

import argparse
import fcntl
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.cache import SOURCES, Row, read, read_rows, standardized
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor
from stdev.pipelines.ayvae.pretrain.config import (
    AHEAD,
    AXIS,
    ENCODER,
    REUSE,
    RUN,
    WINDOW,
    read_json,
    write_json,
)
from stdev.pipelines.ayvae.pretrain.selection import FOCUS
from stdev.pipelines.ayvae.scaling import DATA
from stdev.training.run_paths import data_run_paths, training_run_paths

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_internals"
TRAIN = training_run_paths(RUN)
ONLINE = data_run_paths(RUN)


def log(*parts: object) -> None:
    print(time.strftime("%F %T", time.gmtime()), *parts, flush=True)


class Probe(NamedTuple):
    predictor: Predictor
    output: Path
    standalone: bool

    def yield_device(self) -> None:
        """Admit small chunks only with a full producer buffer or a stalled input stream."""
        if self.standalone:
            return
        started = None
        while True:
            active = read_json(ONLINE.root / "cursor.json")["images"] // (REUSE * WINDOW)
            last = read_json(ONLINE.producer_statistics)["window"]
            building = ONLINE.cache / f".building_{last + 1:08d}"
            try:
                stalled = time.time() - building.stat().st_mtime > 30
            except FileNotFoundError:
                stalled = False
            busy = any((TRAIN.root / "jobs").glob("*.json"))
            buffered = last - active >= AHEAD or (last - active >= 1 and stalled)
            if not busy and (buffered or TRAIN.training_done.exists()):
                break
            if started is None:
                started = time.monotonic()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                log("yielding to", "evaluation" if busy else "encoding", active, last)
            time.sleep(5)
        if started is not None:
            log("resuming after", round(time.monotonic() - started), "seconds", active, last)


@contextmanager
def device_slot(arguments: argparse.Namespace) -> Iterator[Probe]:
    """Serialize separate diagnostic processes and leave memory for the online services."""
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "device.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not arguments.standalone and os.environ.get("CUDA_VISIBLE_DEVICES") != str(ENCODER):
            raise RuntimeError(f"Set CUDA_VISIBLE_DEVICES={ENCODER} on the training machine")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one GPU")
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(0.34, 0)
        if arguments.snapshot:
            snapshot = Path(arguments.snapshot)
        else:
            step = read_json(TRAIN.benchmarks / f"hour_{arguments.hour:02d}" / "done.json")["step"]
            name = f"step_{step:09d}.safetensors"
            snapshot = next(
                p
                for p in (
                    ROOT / name,
                    TRAIN.snapshots / name,
                    TRAIN.snapshots / f"hour_{arguments.hour:02d}.safetensors",
                )
                if p.exists()
            )
        log("loading", snapshot.name, arguments.weights)
        predictor = Predictor(snapshot, arguments.weights)
        metadata = predictor.metadata
        assert int(metadata["seconds"] // 3600) == arguments.hour
        output = ROOT / f"h{arguments.hour:02d}_{arguments.weights}"
        output.mkdir(exist_ok=True)
        if (output / "snapshot.json").exists():
            assert read_json(output / "snapshot.json") == metadata
        write_json(output / "snapshot.json", metadata)
        probe = Probe(predictor, output, arguments.standalone)
        probe.yield_device()
        yield probe
        torch.cuda.synchronize()
        log(
            "finished",
            arguments.study,
            "peak GiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 3),
        )


def save(path: Path, **values: np.ndarray) -> None:
    """Publish a complete chunk with no pickle payloads."""
    for key, value in values.items():
        array = np.asarray(value)
        if array.dtype.hasobject or (array.dtype.kind == "f" and not np.isfinite(array).all()):
            raise ValueError(f"Invalid values in {path.name} {key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npz")
    np.savez(temporary, **values)
    temporary.replace(path)


def mixed_rows() -> list[Row]:
    """Interleave independently shuffled validation examples equally across the four sources."""
    rows = read_rows(DATA / "validation.jsonl")
    assert len({row.digest for row in rows}) == 1024
    rng = np.random.default_rng(874923)
    parts = []
    for source in SOURCES:
        group = [row for row in rows if row.name == source]
        assert len(group) == 256
        rng.shuffle(group)
        parts.append(group)
    return [row for block in zip(*parts, strict=True) for row in block]


class Draw(NamedTuple):
    inputs: tuple[torch.Tensor, ...]
    label: torch.Tensor
    origin: tuple[int, int]


def draw(probe: Probe, row: Row, size: int | None = None) -> Draw:
    """Two paired [2,48,H,W] BF16 flow draws, opposite [2] sigmas, [2,48,H/2,W/2] source, [2] HFF/mask, FP32 velocity labels."""
    seed = int(row.digest[:12], 16) + 808
    source, clean, hff = standardized(read(row), probe.predictor.statistics)
    top = left = 0
    if size is not None:
        generator = np.random.default_rng(seed)
        top, left = (
            int(generator.integers((side - size) // 8 + 1)) * 8 for side in clean.shape[-2:]
        )
        source = source[:, :, top // 2 : (top + size) // 2, left // 2 : (left + size) // 2]
        clean = clean[:, :, top : top + size, left : left + size]
    cuda_rng = torch.Generator(device="cuda").manual_seed(seed)
    normal = torch.randn(1, device="cuda", generator=cuda_rng)
    sigma = torch.cat([normal, -normal]).sigmoid()
    noise = torch.randn((2, *clean.shape[1:]), device="cuda", generator=cuda_rng)
    noisy = clean.lerp(noise, sigma[:, None, None, None])
    mask = torch.rand(2, device="cuda", generator=cuda_rng) >= 0.1
    return Draw(
        (noisy.bfloat16(), sigma, source.bfloat16().expand(2, -1, -1, -1), hff.expand(2), mask),
        noise - clean,
        (top, left),
    )


def axis_groups() -> tuple[list[int], list[int], list[int]]:
    """Split non-panel Axis images into disjoint discovery, validation and test groups."""
    sources = read_json(AXIS / "manifest.json")["source_paths"]
    groups = {}
    for index, path in enumerate(sources):
        if index not in FOCUS:
            groups.setdefault(Path(path).parent.name, []).append(index)
    assert len(groups) == 8
    rng = np.random.default_rng(78216)
    for indices in groups.values():
        rng.shuffle(indices)
    balanced = [i for batch in zip(*groups.values(), strict=False) for i in batch]
    assert len(balanced) >= 320
    return balanced[:128], balanced[128:256], balanced[256:320]


def axis_source(probe: Probe, indices: list[int]) -> torch.Tensor:
    """Raw clean teacher RGB and opaque alpha source [B,48,64,64], FP32."""
    predict = probe.predictor
    return torch.cat(
        [predict.low[indices].cuda(), predict.alpha.expand(len(indices), -1, -1, -1)], 1
    )
