"""Pinned RGB and straight-alpha training streams shared by the AyVAE studies."""

import os
import random
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as parquet
from huggingface_hub import HfApi

from stdev.pipelines.vae.producer import SOURCES, Source

DATASETS = {
    **SOURCES,
    "prism": Source(
        "artplus/PrismLayersPro", "f23130f6f1707f7f435910b9c13920c53e331652", "data/", 0, 0
    ),
}


def files(name: str, seed: int = 421) -> list[str]:
    source = DATASETS[name]
    paths = sorted(
        path
        for path in HfApi(token=os.environ.get("HF_TOKEN")).list_repo_files(
            source.repository, repo_type="dataset", revision=source.revision
        )
        if path.startswith(source.prefix) and path.endswith(".parquet")
    )
    random.Random(seed).shuffle(paths)
    print(name, len(paths), paths[0], flush=True)
    return paths


def layers(path: Path) -> Iterator[tuple[int, bytes]]:
    position = 0
    for batch in parquet.ParquetFile(path).iter_batches(
        8, columns=[f"layer_{index:02}" for index in range(50)]
    ):
        for row in batch.to_pylist():
            for layer in row.values():
                if layer and layer["bytes"]:
                    position += 1
                    yield position, layer["bytes"]
