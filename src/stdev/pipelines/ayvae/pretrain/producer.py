"""Encode the next balanced windows on a dedicated device with checkpoint-aware eviction."""

import argparse
import os
import shutil
import signal
import threading
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from stdev.data.shard_cache import cache_size_bytes
from stdev.hff.immerkaer import estimate_immerkaer
from stdev.pipelines.ayvae.cache import read_rows, write_rows
from stdev.pipelines.ayvae.pretrain.config import (
    AHEAD,
    MULTIPLIER,
    QUOTAS,
    REUSE,
    RUN,
    TEACHER,
    WINDOW,
    read_json,
    window_directory,
    write_json,
)
from stdev.pipelines.ayvae.scaling import DATA
from stdev.pipelines.h3_translator.pretrain.config import area_class_of
from stdev.storage.environment import load_env_file
from stdev.training.run_paths import RunPaths, data_run_paths
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

if TYPE_CHECKING:
    from stdev.pipelines.ayvae.pretrain.inputs import Pair


def configure_downloads(paths: RunPaths) -> None:
    """Select the Hub transport for this producer before the source readers import it."""
    if (paths.control / "use_xet").is_file():
        os.environ["HF_HUB_DISABLE_XET"] = "0"
        os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "8")
        os.environ.setdefault("HF_XET_CACHE", str(paths.root / "input" / ".xet"))
        print("Using Xet for Hub shard downloads", flush=True)


class Encoder:
    """Cache opaque means by exact spatial extent, including boundary effects."""

    def __init__(self) -> None:
        self.codec = SteppeRGBAVAE(TEACHER).model
        self.opaque = {}

    def encode(self, pair: "Pair", directory: Path) -> None:
        codes = {}
        for key, array in [("source", pair.source), ("target", pair.target)]:
            values = torch.from_numpy(np.require(array, requirements=["W"])).cuda()
            pixels = values.permute(2, 0, 1)[None].float() / 255
            if key == "target":
                codes["hff"] = estimate_immerkaer(pixels).cpu()
            if pixels.shape[1] == 4:
                latent = self.codec.encode(pixels)[:, :, 0].bfloat16().cpu()
            else:
                shape = tuple(pixels.shape[-2:])
                if shape not in self.opaque:
                    alpha = self.codec.alpha.encode(torch.ones_like(pixels[:, :1]))
                    self.opaque[shape] = alpha[:, :, 0].bfloat16().cpu()
                rgb = self.codec.rgb.encode(pixels)[:, :, 0].bfloat16().cpu()
                latent = torch.cat([rgb, self.opaque[shape]], dim=1)
            codes[key] = latent.contiguous()
        if not all(tensor.isfinite().all() for tensor in codes.values()):
            raise ValueError("Nonfinite AyVAE encoding")
        pair.row = pair.row._replace(hff=codes["hff"].item())
        save_file(codes, directory / (pair.row.digest + ".safetensors"))


def evict(paths: RunPaths, oldest: int) -> None:
    """Retain both locally resumable checkpoints' windows and every future window."""
    for directory in paths.cache.iterdir():
        if directory.name.isdecimal() and int(directory.name) < oldest:
            shutil.rmtree(directory)


def excluded_digests() -> set[str]:
    excluded = set()
    for name in ("validation", "test", "calibration", "records_0"):
        path = DATA / (name + ".jsonl")
        if path.exists():
            excluded.update(row.digest for row in read_rows(path))
    return excluded


@torch.inference_mode()
def produce(paths: RunPaths, seconds: int, maximum: int, stop: threading.Event) -> None:
    configure_downloads(paths)
    from stdev.pipelines.ayvae.pretrain.inputs import SourceWorker, WindowDigests, release_shards

    stream_timeout = 1200 if (paths.control / "use_xet").is_file() else 420
    start = time.monotonic()
    deadline = start + seconds if seconds else float("inf")
    state = read_json(paths.producer_state)
    index = max(state.get("next", 0), read_json(paths.root / "cursor.json").get("oldest", 0))
    while window_directory(paths, index).exists():
        state = read_json(window_directory(paths, index) / "state.json") or state
        index += 1
    cursor = state.get("sources", {})
    digests = WindowDigests(excluded_digests())
    workers = {}
    encoder = None
    built = 0
    try:
        while not stop.is_set() and time.monotonic() < deadline:
            position = read_json(paths.root / "cursor.json")
            active = position.get("images", 0) // (REUSE * WINDOW)
            evict(paths, position.get("oldest", 0))
            if paths.encoder_pause.exists() or index > active + AHEAD:
                stop.wait(3.0)
                continue
            if window_directory(paths, index).is_dir():
                state = read_json(window_directory(paths, index) / "state.json") or state
                write_json(paths.producer_state, state)
                index += 1
                if workers:
                    print("Reopening source streams beyond recovered data", flush=True)
                    return
                cursor = state.get("sources", {})
                continue
            if shutil.disk_usage(paths.root).free < 18 * 2**30:
                raise RuntimeError("Insufficient disk for another training window")
            if not workers:
                for name in QUOTAS:
                    workers[name] = SourceWorker(
                        paths, name, cursor.get(name, (0, 0)), digests, stop, index
                    )
                encoder = Encoder()
            temporary = paths.cache / f".building_{index:08d}"
            if temporary.exists():
                shutil.rmtree(temporary)
            temporary.mkdir()
            previous = dict(cursor)
            rows = []
            tokens = 0
            started = time.monotonic()
            stamp = started
            for offset in range(WINDOW):
                if stop.is_set() or time.monotonic() >= deadline:
                    return
                while paths.encoder_pause.exists() and not stop.is_set():
                    stop.wait(1)
                name = tuple(QUOTAS)[offset % len(QUOTAS)]
                pair = workers[name].get(min(deadline, time.monotonic() + stream_timeout))
                if pair is None:
                    if stop.is_set() or time.monotonic() >= deadline:
                        return
                    raise TimeoutError(f"{name} stream stalled during window {index}")
                encoder.encode(pair, temporary)
                rows.append(pair.row)
                cursor[name] = pair.position
                tokens += pair.row.tokens
                now = time.monotonic()
                if now - stamp >= 20:
                    stamp = now
                    print(
                        "encoding",
                        index,
                        offset + 1,
                        f"{len(rows) / (now - started):.2f} pairs/s",
                        flush=True,
                    )
            for name, quotas in QUOTAS.items():
                counts = Counter(
                    area_class_of(r.width, r.height).name for r in rows if r.name == name
                )
                assert [counts[f"area_{i}"] for i in range(8)] == [q * MULTIPLIER for q in quotas]
            if len({r.digest for r in rows}) != WINDOW:
                raise ValueError("Duplicate input digest in window")
            elapsed = time.monotonic() - started
            state = dict(
                next=index + 1, sources=cursor, total_pairs=state.get("total_pairs", 0) + WINDOW
            )
            write_rows(temporary / "rows.jsonl", rows)
            write_json(temporary / "state.json", state)
            temporary.rename(window_directory(paths, index))
            write_json(paths.producer_state, state)
            release_shards(paths, previous, cursor)
            statistics = dict(
                window=index,
                pairs=WINDOW,
                shapes=len({(r.width, r.height) for r in rows}),
                pairs_s=WINDOW / elapsed,
                tokens_s=tokens / elapsed,
                seconds=elapsed,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                cache_gib=cache_size_bytes(paths.cache) / 2**30,
                free_gib=shutil.disk_usage(paths.root).free / 2**30,
                total_pairs=state["total_pairs"],
                variants=dict(Counter(r.variant for r in rows)),
            )
            write_json(paths.producer_statistics, statistics)
            write_json(paths.statistics / f"window_{index:08d}.json", statistics)
            print("committed", statistics, flush=True)
            digests.release(index)
            index += 1
            built += 1
            if maximum and built >= maximum:
                break
    finally:
        stop.set()
        for worker in workers.values():
            worker.thread.join(timeout=24)
        print("producer stopped", built, "commits", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-run-name", default=RUN)
    parser.add_argument("--max-seconds", type=int, default=0)
    parser.add_argument("--max-windows", type=int, default=0)
    arguments = parser.parse_args()
    load_env_file()
    cv2.setNumThreads(1)
    paths = data_run_paths(arguments.data_run_name)
    paths.create()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    produce(paths, arguments.max_seconds, arguments.max_windows, stop)


if __name__ == "__main__":
    main()
