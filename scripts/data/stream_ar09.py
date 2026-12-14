"""Pack remaining HR rows directly from parquet, bypassing intermediate PNGs."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as parquet
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from stdev.data.image_tools import crop_maximal_rectangle
from stdev.paths import CACHE_DIRECTORY, ENV_PATH, SOURCES_DIRECTORY, TRAINING_DATA_DIRECTORY

DATA = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k"
STAGING = CACHE_DIRECTORY / "ar09_staging"
REVISION = "2ab06f3da913268378cb348c88b8b361f60f114f"


def pack(index: int, workers: ThreadPoolExecutor) -> None:
    target = DATA / f"{index:03d}.npy"
    if target.exists():
        return
    filename = f"data/train_x4-{index:05d}-of-00206.parquet"
    source = SOURCES_DIRECTORY / "4klsdb_parquet" / filename
    if not source.exists():
        source = Path(
            hf_hub_download(
                "SingleBicycle/4KLSDB",
                filename,
                repo_type="dataset",
                revision=REVISION,
                local_dir=STAGING,
            )
        )
    table = parquet.ParquetFile(source)
    rows = table.metadata.num_rows
    temporary = STAGING / f"{index:03d}.tmp"
    array = np.lib.format.open_memmap(temporary, "w+", np.uint8, (rows, 1024, 1024, 3))

    def convert(item: tuple[int, dict]) -> None:
        row, record = item
        image = cv2.imdecode(np.frombuffer(record["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image is not None and min(image.shape[:2]) >= 1024
        crop = crop_maximal_rectangle(image, 1024, 1024)
        cv2.cvtColor(crop, cv2.COLOR_BGR2RGB, dst=array[row])

    start = 0
    for batch in table.iter_batches(64, columns=["hr"]):
        list(workers.map(convert, enumerate(batch.column("hr").to_pylist(), start=start)))
        start += len(batch)
    assert start == rows
    array.flush()
    packed = temporary.with_suffix(".npy")
    temporary.replace(packed)
    target.symlink_to(packed.relative_to(DATA, walk_up=True))
    if STAGING.resolve() in source.resolve().parents:
        source.unlink()
    print(index, rows, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=10)
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    load_dotenv(ENV_PATH)
    STAGING.mkdir(exist_ok=True, parents=True)
    DATA.mkdir(exist_ok=True, parents=True)
    if arguments.rank is None:
        names = []
        for index in range(79):
            shard = np.load(DATA / f"{index:03d}.npy", mmap_mode="r")
            assert shard.shape[1:] == (1024, 1024, 3) and shard.dtype == np.uint8
            names.extend(f"{index:03d}_{row:04d}.png" for row in range(len(shard)))
        assert len(names) <= 50000
        (DATA / "manifest.json").write_text(json.dumps(names, indent=2))
        print(len(names))
        return
    with ThreadPoolExecutor(6) as workers:
        for index in range(arguments.start + arguments.rank, 79, arguments.world_size):
            pack(index, workers)


if __name__ == "__main__":
    main()
