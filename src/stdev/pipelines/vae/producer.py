"""Online, bounded, lossless RGB crops for the local VAE."""

import argparse
import asyncio
import io
import ipaddress
import json
import queue
import random
import socket
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
import cv2
import numpy as np
import pyarrow.parquet as parquet
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from stdev.data.shard_cache import cache_size_bytes
from stdev.data.sources import relaion
from stdev.paths import BENCHMARK_CACHE_DIRECTORY
from stdev.storage.environment import load_env_file
from stdev.training.run_paths import RunPaths, data_run_paths

SIDE = 640
SHARD_ROWS = 32
EXCLUDED_4KLSDB = (24680, 26573, 28922, 33187, 34421, 42983, 49510)


@dataclass(frozen=True)
class Source:
    repository: str
    revision: str
    prefix: str
    rate: float
    gigabytes: int


SOURCES = {
    "4klsdb": Source(
        "SingleBicycle/4KLSDB", "2ab06f3da913268378cb348c88b8b361f60f114f", "data/train_x4-", 16, 40
    ),
    "relaion": Source(
        relaion.RELAION_DATASET_NAME, "a4d20d6dfd2a1664aabaf6df80fcf740d180cc62", "part-", 12, 24
    ),
    "danbooru": Source(
        "aipracticecafe/curated-danbooru-2026",
        "47be3c0a1fca0d4d198e4fa28ab7758473a104b1",
        "data_shard_",
        7,
        16,
    ),
}


def thumbnail(image: np.ndarray) -> np.ndarray:
    """Centered square, area-resampled 32×32 luminance in RGB order."""
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    square = image[top : top + side, left : left + side]
    scaled = cv2.resize(square, (32, 32), interpolation=cv2.INTER_AREA)
    gray = scaled.astype(np.float32) @ np.asarray([0.2126, 0.7152, 0.0722], np.float32)
    gray -= gray.mean()
    return gray / max(float(np.linalg.norm(gray)), 1e-6)


def reference() -> np.ndarray:
    pixels = np.load(BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy", mmap_mode="r")
    assert pixels.shape == (1000, 1024, 1024, 3)
    small = np.stack([thumbnail(image) for image in pixels])
    return np.concatenate([small, small[:, :, ::-1]]).reshape(2000, -1)


def decode(item: tuple[int, bytes]) -> tuple[np.ndarray, np.ndarray] | None:
    """Check dimensions and return a training square and a full-frame leakage signature."""
    seed, data = item
    try:
        if data[4:12] != b"ftypavif":
            with Image.open(io.BytesIO(data)) as header:
                if header.width * header.height > 64_000_000 or min(header.size) < 384:
                    return None
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or min(image.shape[:2]) < 384:
            return None
    except (ValueError, OSError, Image.DecompressionBombError, cv2.error, SyntaxError):
        return None
    descriptor = thumbnail(image[:, :, ::-1])
    height, width = image.shape[:2]
    maximum = min(height, width)
    generator = random.Random(seed)
    mode = generator.random()
    output_side = (
        1024 if mode < 0.5 else (maximum if mode < 0.7 else round(2 ** generator.uniform(9.33, 11)))
    )
    side = min(maximum, max(SIDE, round(SIDE * maximum / output_side)))
    top, left = generator.randrange(height - side + 1), generator.randrange(width - side + 1)
    crop = image[top : top + side, left : left + side]
    interpolation = cv2.INTER_AREA if side >= SIDE else cv2.INTER_LANCZOS4
    resized = cv2.resize(crop, (SIDE, SIDE), interpolation=interpolation)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), descriptor


def external_socket(address: tuple) -> socket.socket:
    family, kind, protocol, _, target = address
    if not ipaddress.ip_address(target[0]).is_global or target[1] not in (80, 443):
        raise OSError("Only public image URLs are supported")
    return socket.socket(family, kind, protocol)


def urls(path: Path) -> list[str]:
    table = parquet.read_table(path, columns=["URL", "WIDTH", "HEIGHT", "pwatermark", "punsafe"])
    result = []
    for batch in table.to_batches(16384):
        for url, width, height, watermark, unsafe in zip(
            *(column.to_pylist() for column in batch.columns), strict=True
        ):
            if (
                not url
                or not url.startswith(("https://", "http://"))
                or min(width or 0, height or 0) < 768
                or watermark is None
                or not watermark < relaion.MAX_WATERMARK_PROBABILITY
                or unsafe is None
                or not unsafe < min(0.1, relaion.MAX_UNSAFE_PROBABILITY)
            ):
                continue
            result.append(url)
    random.Random(path.name).shuffle(result)
    return result


async def download_urls(
    jobs: Iterator[tuple[int, str]], output: queue.Queue, stop: threading.Event
) -> None:
    connector = aiohttp.TCPConnector(limit=96, limit_per_host=3, socket_factory=external_socket)
    timeout = aiohttp.ClientTimeout(total=16, connect=5)
    async with aiohttp.ClientSession(
        connector=connector, timeout=timeout, headers={"User-Agent": relaion.USER_AGENT}
    ) as session:

        async def worker() -> None:
            for position, url in jobs:
                if stop.is_set():
                    return
                try:
                    parsed = urlsplit(url)
                    if parsed.username or parsed.password or parsed.port not in (None, 80, 443):
                        continue
                    data = await relaion.fetch_image(session, url)
                except (ValueError, OSError):
                    continue
                if data:
                    while not stop.is_set():
                        try:
                            output.put_nowait((position, data))
                            break
                        except queue.Full:
                            await asyncio.sleep(0.15)

        await asyncio.gather(*(worker() for _ in range(96)))


def images(path: Path, source: str, offset: int) -> Iterator[tuple[int, bytes]]:
    if source == "relaion":
        output = queue.Queue(maxsize=96)
        stop = threading.Event()
        jobs = urls(path)
        print(source, "eligible URLs", len(jobs), flush=True)
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(
                asyncio.run, download_urls(enumerate(jobs[offset:], offset + 1), output, stop)
            )
            try:
                while not future.done() or not output.empty():
                    try:
                        yield output.get(timeout=30)
                    except queue.Empty:
                        if not future.done():
                            raise RuntimeError("ReLAION produced no images for 30 seconds")
                future.result()
            finally:
                stop.set()
        return
    position = 0
    if source == "danbooru":
        table = parquet.read_table(path, columns=["image", "prompt"])
        for index, prompt in enumerate(table["prompt"].to_pylist()):
            tags = {tag.strip() for tag in prompt.lower().split(",")}
            if "general" in tags and not tags.intersection(
                {"sensitive", "explicit", "questionable", "loli", "shota", "nude", "nsfw"}
            ):
                position += 1
                if position > offset:
                    yield position, table["image"][index].as_py()
        return
    number = int(path.name.split("-")[1])
    index = number * 629
    for batch in parquet.ParquetFile(path).iter_batches(32, columns=["hr"]):
        for record in batch.column(0).to_pylist():
            if index not in EXCLUDED_4KLSDB:
                position += 1
                if position > offset:
                    yield position, record["bytes"]
            index += 1


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def store(directory: Path, rows: list[np.ndarray], gigabytes: int) -> None:
    target = directory / f"{time.time_ns()}.npy"
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, np.stack(rows), allow_pickle=False)
    temporary.replace(target)
    count = int((gigabytes * 1024**3) // target.stat().st_size)
    for old in sorted(directory.glob("*.npy"))[:-count]:
        old.unlink()


def produce(paths: RunPaths, name: str, duration: float) -> None:
    spec = SOURCES[name]
    directory = paths.cache / name
    directory.mkdir(exist_ok=True, parents=True)
    metadata = paths.statistics / f"{name}.json"
    state = (
        json.loads(metadata.read_text())
        if metadata.exists()
        else dict(shard=0, rows=0, rejected=0, overlaps=0, cursor=0)
    )
    files = sorted(
        filename
        for filename in HfApi().list_repo_files(
            spec.repository, revision=spec.revision, repo_type="dataset"
        )
        if filename.endswith(".parquet") and filename.startswith(spec.prefix)
    )
    assert files
    files[1:] = random.Random(812).sample(files[1:], len(files) - 1)
    cache = paths.root / "staging" / spec.repository.split("/")[-1]
    axis = reference()
    rows = []
    started = time.monotonic()
    initial = state["rows"]
    rng = random.Random(f"{name}-{initial}")
    print(
        name,
        "starting",
        state,
        "files",
        len(files),
        "cached MB",
        cache_size_bytes(directory) // 10**6,
        flush=True,
    )

    def done() -> bool:
        return paths.stop_request.exists() or bool(
            duration and time.monotonic() - started >= duration
        )

    with ThreadPoolExecutor(8 if name == "4klsdb" else 4) as workers:
        while not done():
            filename = files[state["shard"] % len(files)]
            try:
                path = Path(
                    hf_hub_download(
                        spec.repository,
                        filename,
                        repo_type="dataset",
                        revision=spec.revision,
                        local_dir=cache,
                    )
                )
            except Exception as error:
                print(name, "retry download", filename, type(error).__name__, flush=True)
                time.sleep(10)
                continue
            print(name, "read", filename, flush=True)
            data = images(path, name, state["cursor"])
            while not done():
                items = [item for item in (next(data, None) for _ in range(16)) if item is not None]
                if not items:
                    break
                state["cursor"] = max(state["cursor"], max(position for position, _ in items))
                batch = [(rng.getrandbits(63), image) for _, image in items]
                decoded = [item for item in workers.map(decode, batch) if item is not None]
                state["rejected"] += len(batch) - len(decoded)
                if not decoded:
                    continue
                scores = np.stack([item[1].flatten() for item in decoded]) @ axis.T
                for (pixels, _), score in zip(decoded, scores.max(1), strict=True):
                    if score > 0.975:
                        state["overlaps"] += 1
                        continue
                    rows.append(pixels)
                    if len(rows) == SHARD_ROWS:
                        store(directory, rows, spec.gigabytes)
                        rows.clear()
                        state["rows"] += SHARD_ROWS
                        elapsed = time.monotonic() - started
                        produced = state["rows"] - initial
                        state.update(
                            file=filename, rate=round(produced / elapsed, 2), updated=time.time()
                        )
                        write_json(metadata, state)
                        if produced == SHARD_ROWS or produced % 512 == 0:
                            print(name, state, flush=True)
                        delay = produced / spec.rate - elapsed
                        if delay > 0:
                            time.sleep(min(delay, 5))
            data.close()
            if done():
                break
            state.update(shard=state["shard"] + 1, cursor=0)
            write_json(metadata, state)
            path.unlink(missing_ok=True)
    print(name, "finished", state, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument("--run-name", default="vae_data_v1")
    parser.add_argument("--max-seconds", type=float, default=0)
    args = parser.parse_args()
    load_env_file()
    cv2.setNumThreads(1)
    paths = data_run_paths(args.run_name)
    paths.create()
    produce(paths, args.source, args.max_seconds)


if __name__ == "__main__":
    main()
