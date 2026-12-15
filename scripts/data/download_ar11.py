"""Pack the first 32 pinned AR09 photo shards for AR11."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from dotenv import load_dotenv

from stdev.paths import CACHE_DIRECTORY, ENV_PATH, REPOSITORY_ROOT, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
import stream_ar09

SHARDS = 32
DIRECTORY = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_20k"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int)
    parser.add_argument("--world-size", type=int, default=8)
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    load_dotenv(ENV_PATH)
    stream_ar09.DATA = DIRECTORY
    stream_ar09.STAGING = CACHE_DIRECTORY / "ar11_staging"
    for folder in (DIRECTORY, stream_ar09.STAGING):
        folder.mkdir(exist_ok=True, parents=True)
    if arguments.rank is not None:
        with ThreadPoolExecutor(6) as workers:
            for index in range(arguments.rank, SHARDS, arguments.world_size):
                stream_ar09.pack(index, workers)
        return
    names = []
    for index in range(SHARDS):
        shard = np.load(DIRECTORY / f"{index:03d}.npy", mmap_mode="r")
        assert shard.shape[1:] == (1024, 1024, 3) and shard.dtype == np.uint8
        names.extend(f"{index:03d}_{row:04d}.png" for row in range(len(shard)))
    assert len(names) >= 20000
    (DIRECTORY / "manifest.json").write_text(json.dumps(names, indent=2))
    print(len(names))


if __name__ == "__main__":
    main()
