"""Pinned source shards for the AyVAE scaling experiment."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stdev.storage.environment import load_env_file

load_env_file()

from huggingface_hub import hf_hub_download

from stdev.paths import SOURCES_DIRECTORY
from stdev.pipelines.ayvae.sources import DATASETS, files

DIRECTORY = SOURCES_DIRECTORY / "ayvae_scaling"


def download(name: str, path: str) -> Path:
    source = DATASETS[name]
    return Path(
        hf_hub_download(
            source.repository,
            path,
            repo_type="dataset",
            revision=source.revision,
            local_dir=DIRECTORY / name,
        )
    )


def stage(name: str) -> None:
    for path in files(name)[: int(sys.argv[1]) if name != "relaion" else 1]:
        result = download(name, path)
        print(name, result.name, result.stat().st_size, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(stage, DATASETS))
