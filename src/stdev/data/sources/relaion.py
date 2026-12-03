"""
ReLAION-high-resolution source: metadata shards from the Hugging Face Hub (filtered, shuffled per shard, iterated from
a resumable position) and asynchronous url download workers that put verified image bytes into a queue.
"""

import asyncio
import io
import json
import math
import multiprocessing
import queue
import random
import signal
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event
from pathlib import Path
from typing import Iterator

import aiohttp
import pyarrow.parquet as parquet
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

RELAION_DATASET_NAME = "laion/relaion-high-resolution"
MAX_WATERMARK_PROBABILITY = 0.5
MAX_UNSAFE_PROBABILITY = 0.5
METADATA_SHUFFLE_SEED = 0

DOWNLOAD_CONCURRENCY_PER_PROCESS = 256
MAX_CONNECTIONS_PER_HOST = 4
CONNECT_TIMEOUT_SECONDS = 5.0
TOTAL_TIMEOUT_SECONDS = 20.0
MAX_IMAGE_BYTES = 30 * 1024 * 1024
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) research-dataset-downloader"
QUEUE_TIMEOUT_SECONDS = 1.0


@dataclass
class ImageJob:
    url: str
    caption: str


@dataclass
class SourcePosition:
    """
    Position of the next row to read: list index into the shard order and row offset inside it.
    """

    shard_order_index: int = 0
    row_offset: int = 0

    def save(self, path: Path) -> None:
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(self.__dict__))
        temporary_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> "SourcePosition":
        if not path.exists():
            return cls()
        return cls(**json.loads(path.read_text()))


def list_metadata_files() -> list[str]:
    return sorted(
        file_name
        for file_name in HfApi().list_repo_files(RELAION_DATASET_NAME, repo_type="dataset")
        if file_name.endswith(".parquet")
    )


def load_filtered_shard(file_name: str, min_source_side: int) -> list[ImageJob]:
    """
    Rows of one metadata shard that pass the size, watermark and safety filters, shuffled with a
    fixed seed.
    """
    shard_path = hf_hub_download(RELAION_DATASET_NAME, file_name, repo_type="dataset")
    table = parquet.read_table(
        shard_path, columns=["URL", "TEXT", "WIDTH", "HEIGHT", "pwatermark", "punsafe"]
    ).to_pydict()
    jobs: list[ImageJob] = []
    for url, caption, width, height, watermark, unsafe in zip(
        table["URL"],
        table["TEXT"],
        table["WIDTH"],
        table["HEIGHT"],
        table["pwatermark"],
        table["punsafe"],
    ):
        if url is None or width is None or height is None:
            continue
        if min(width, height) < min_source_side:
            continue
        if watermark is None or math.isnan(watermark) or watermark >= MAX_WATERMARK_PROBABILITY:
            continue
        if unsafe is None or math.isnan(unsafe) or unsafe >= MAX_UNSAFE_PROBABILITY:
            continue
        jobs.append(ImageJob(url, caption or ""))
    random.Random(f"{METADATA_SHUFFLE_SEED}-{file_name}").shuffle(jobs)
    return jobs


def iterate_jobs(
    shard_indices: list[int], min_source_side: int, position: SourcePosition
) -> Iterator[tuple[ImageJob, SourcePosition]]:
    """
    Yields jobs from the shards in the given order, starting at position, with the position of
    the row after each job.
    """
    file_names = list_metadata_files()
    for shard_order_index in range(position.shard_order_index, len(shard_indices)):
        jobs = load_filtered_shard(file_names[shard_indices[shard_order_index]], min_source_side)
        start_offset = position.row_offset if shard_order_index == position.shard_order_index else 0
        for row_offset in range(start_offset, len(jobs)):
            yield jobs[row_offset], SourcePosition(shard_order_index, row_offset + 1)


async def fetch_image(session: aiohttp.ClientSession, url: str) -> bytes | None:
    """
    returns:
        raw bytes of a valid image, None for any failure
    """
    try:
        async with session.get(url) as response:
            if response.status != 200:
                return None
            buffer = bytearray()
            async for chunk in response.content.iter_chunked(64 * 1024):
                buffer.extend(chunk)
                if len(buffer) > MAX_IMAGE_BYTES:
                    return None
    except Exception:
        return None
    try:
        with Image.open(io.BytesIO(buffer)) as image:
            image.verify()
    except Exception:
        return None
    return bytes(buffer)


async def download_loop(
    job_queue: multiprocessing.Queue,
    image_queue: multiprocessing.Queue,
    stop_event: Event,
    attempt_counter: Synchronized,
    success_counter: Synchronized,
) -> None:
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=4)
    pending_jobs: asyncio.Queue = asyncio.Queue(maxsize=2 * DOWNLOAD_CONCURRENCY_PER_PROCESS)

    def get_job() -> tuple[str, str] | None:
        try:
            return job_queue.get(timeout=QUEUE_TIMEOUT_SECONDS)
        except queue.Empty:
            return None

    def put_image(item: tuple[str, str, bytes]) -> None:
        while not stop_event.is_set():
            try:
                image_queue.put(item, timeout=QUEUE_TIMEOUT_SECONDS)
                return
            except queue.Full:
                continue

    async def feeder() -> None:
        while not stop_event.is_set():
            job = await loop.run_in_executor(executor, get_job)
            if job is not None:
                await pending_jobs.put(job)

    async def worker(session: aiohttp.ClientSession) -> None:
        while not stop_event.is_set():
            try:
                url, caption = await asyncio.wait_for(pending_jobs.get(), QUEUE_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                continue
            content = await fetch_image(session, url)
            with attempt_counter.get_lock():
                attempt_counter.value += 1
            if content is None:
                continue
            with success_counter.get_lock():
                success_counter.value += 1
            await loop.run_in_executor(executor, put_image, (url, caption, content))

    connector = aiohttp.TCPConnector(
        limit=DOWNLOAD_CONCURRENCY_PER_PROCESS,
        limit_per_host=MAX_CONNECTIONS_PER_HOST,
        ttl_dns_cache=600,
        ssl=False,
        enable_cleanup_closed=True,
    )
    timeout = aiohttp.ClientTimeout(total=TOTAL_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
    async with aiohttp.ClientSession(
        connector=connector, timeout=timeout, headers={"User-Agent": USER_AGENT}
    ) as session:
        tasks = [asyncio.create_task(feeder())] + [
            asyncio.create_task(worker(session)) for _ in range(DOWNLOAD_CONCURRENCY_PER_PROCESS)
        ]
        await asyncio.gather(*tasks)
    executor.shutdown(wait=False, cancel_futures=True)


def run_download_worker(
    job_queue: multiprocessing.Queue,
    image_queue: multiprocessing.Queue,
    stop_event: Event,
    attempt_counter: Synchronized,
    success_counter: Synchronized,
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    image_queue.cancel_join_thread()
    asyncio.run(download_loop(job_queue, image_queue, stop_event, attempt_counter, success_counter))
