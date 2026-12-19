"""Bounded streaming reads, real target area assignment and H3-style crops."""

import hashlib
import io
import os
import queue
import random
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from stdev.data.corruption import downscale_variant, draw_jpeg_quality, draw_variant
from stdev.pipelines.ayvae.cache import Row
from stdev.pipelines.ayvae.pretrain.config import MULTIPLIER, QUOTAS, read_json, write_json
from stdev.pipelines.ayvae.sources import DATASETS, files, layers
from stdev.pipelines.h3_translator.pretrain.config import area_class_of
from stdev.pipelines.h3_translator.pretrain.corruption import draw_target_size, large_crop_region
from stdev.pipelines.vae.producer import images
from stdev.training.run_paths import RunPaths


@dataclass
class Pair:
    row: Row
    position: tuple[int, int]
    source: np.ndarray
    target: np.ndarray


def shard_paths(paths: RunPaths, name: str) -> list[str]:
    location = paths.statistics / f"{name}.json"
    paths_list = read_json(location).get("shards")
    if not paths_list:
        paths_list = files(name, seed=98027)
        write_json(location, dict(shards=paths_list))
    return paths_list


def release_shards(
    paths: RunPaths, previous: dict[str, Sequence[int]], current: dict[str, Sequence[int]]
) -> None:
    """Drop completed shard files only after committing the new source positions."""
    for name, (number, _) in current.items():
        start = previous.get(name, (0, 0))[0]
        if start >= number:
            continue
        listing = shard_paths(paths, name)
        directory = (paths.root / "input" / name).resolve()
        for index in range(start, number):
            key = listing[index % len(listing)]
            if key == listing[number % len(listing)]:
                continue
            file = directory / key
            if directory in file.resolve().parents:
                file.unlink(missing_ok=True)


def samples(
    paths: RunPaths, name: str, cursor: tuple[int, int], stop: threading.Event
) -> Iterator[tuple[tuple[int, int], bytes]]:
    """Read pinned shards until stopped. Retain files needed to replay the open window."""
    from huggingface_hub import hf_hub_download

    source = DATASETS[name]
    number, offset = cursor
    listing = shard_paths(paths, name)
    staging = paths.root / "input" / name
    failures = 0
    while not stop.is_set():
        key = listing[number % len(listing)]
        try:
            local = Path(
                hf_hub_download(
                    source.repository,
                    key,
                    repo_type="dataset",
                    revision=source.revision,
                    local_dir=staging,
                    token=os.environ.get("HF_TOKEN"),
                )
            )
            print("opened", name, number, key, offset, flush=True)
            stream = layers(local) if name == "prism" else images(local, name, offset)
            try:
                for position, payload in stream:
                    if stop.is_set():
                        return
                    if name == "prism" and position <= offset:
                        continue
                    failures = 0
                    yield (number, position), payload
            finally:
                stream.close()
        except Exception as error:
            failures += 1
            print("stream retry", name, number, type(error).__name__, failures, flush=True)
            if failures > 6:
                raise
            stop.wait(5 * failures)
            if failures % 3:
                continue
        number += 1
        offset = 0


def choose_size(
    width: int, height: int, remaining: list[int], generator: random.Random
) -> tuple[int, int, int] | None:
    """Sample H3 shapes subject to the remaining post-rounding area counts."""
    maximum = int(area_class_of(width // 64 * 64, height // 64 * 64).name.split("_")[-1])
    available = [i for i in range(maximum + 1) if remaining[i]]
    if not available:
        return None
    preferred = generator.choices(available, [remaining[i] * (i + 1) ** 2 for i in available])[0]
    alternate = None
    for _ in range(64):
        w, h = draw_target_size(width, height, generator)
        area = int(area_class_of(w, h).name.split("_")[-1])
        if area == preferred:
            return w, h, area
        if remaining[area] and alternate is None:
            alternate = w, h, area
    return alternate


def crop(
    payload: bytes, name: str, remaining: list[int], generator: random.Random
) -> tuple[np.ndarray, np.ndarray, str, int] | None:
    """Create one aligned uint8 HWC RGB(A) pair with a clean high and corrupted low image."""
    layer = name == "prism"
    try:
        with Image.open(io.BytesIO(payload)) as header:
            width, height = header.size
            if min(width, height) < (300 if layer else 512) or width * height > 48000000:
                return None
            if layer and "A" not in header.getbands():
                return None
        image = cv2.imdecode(
            np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED if layer else cv2.IMREAD_COLOR
        )
        if image is None or image.dtype != np.uint8:
            return None
        if layer and (image.ndim != 3 or image.shape[2] != 4):
            return None
        height, width = image.shape[:2]
        if min(height, width) < 512:
            if not layer or min(height, width) < 300:
                return None
            ratio = 512 / min(height, width)
            width, height = round(width * ratio), round(height * ratio)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)
        size = choose_size(width, height, remaining, generator)
        if size is None:
            return None
        width, height, area = size
        region = large_crop_region(image, width, height, generator)
        high = cv2.resize(region, (width, height), interpolation=cv2.INTER_AREA)
        high = cv2.cvtColor(high, cv2.COLOR_BGRA2RGBA if layer else cv2.COLOR_BGR2RGB)
        if layer and (high[:, :, 3].min() == 255 or high[:, :, 3].max() == 0):
            return None
        variant = draw_variant(generator)
        low = downscale_variant(
            np.ascontiguousarray(high[:, :, :3]), variant, draw_jpeg_quality(generator)
        )
        if layer:
            alpha = cv2.resize(
                high[:, :, 3], (width // 2, height // 2), interpolation=cv2.INTER_LINEAR
            )
            low = np.dstack([low, alpha])
        return low, high, variant, area
    except (OSError, ValueError, SyntaxError, cv2.error, Image.DecompressionBombError):
        return None


class WindowDigests:
    """Reserve each accepted payload once per window, even across source queues."""

    def __init__(self, excluded: set[str]) -> None:
        self.excluded = excluded
        self.windows: dict[int, set[str]] = {}
        self.lock = threading.Lock()

    def reserve(self, index: int, digest: str) -> bool:
        with self.lock:
            seen = self.windows.setdefault(index, set())
            if digest in seen or digest in self.excluded:
                return False
            seen.add(digest)
            return True

    def release(self, index: int) -> None:
        with self.lock:
            del self.windows[index]


class SourceWorker:
    """One bounded decode queue per pinned source, in deterministic shard order."""

    def __init__(
        self,
        paths: RunPaths,
        name: str,
        cursor: tuple[int, int],
        digests: WindowDigests,
        stop: threading.Event,
        index: int,
    ) -> None:
        self.name = name
        self.stop = stop
        self.output = queue.Queue(maxsize=12)
        self.stream = samples(paths, name, cursor, stop)
        self.digests = digests
        self.error = None
        self.next_index = index
        self.thread = threading.Thread(target=self.run, daemon=True, name=name)
        self.thread.start()

    def run(self) -> None:
        try:
            while not self.stop.is_set():
                generator = random.Random(f"ayvae-v1-{self.next_index}-{self.name}")
                remaining = [units * MULTIPLIER for units in QUOTAS[self.name]]
                while any(remaining) and not self.stop.is_set():
                    position, payload = next(self.stream)
                    digest = hashlib.sha256(payload).hexdigest()
                    if digest in self.digests.excluded:
                        continue
                    result = crop(payload, self.name, remaining, generator)
                    if result is None or not self.digests.reserve(self.next_index, digest):
                        continue
                    low, high, variant, area = result
                    row = Row(self.name, digest, *high.shape[:2], variant, 0.0)
                    pair = Pair(row, position, low, high)
                    while not self.stop.is_set():
                        try:
                            self.output.put(pair, timeout=1.0)
                            break
                        except queue.Full:
                            continue
                    remaining[area] -= 1
                self.next_index += 1
        except BaseException as error:
            self.error = error
        finally:
            self.stream.close()

    def get(self, deadline: float) -> Pair | None:
        while not self.stop.is_set() and time.monotonic() < deadline:
            try:
                return self.output.get(timeout=1.0)
            except queue.Empty:
                if self.error is not None:
                    raise RuntimeError(f"{self.name} input stopped") from self.error
        return None
