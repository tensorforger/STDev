"""Use disjoint scaling training pools to start the pipeline with fully balanced windows."""

import argparse
import random
from collections import defaultdict

from stdev.pipelines.ayvae.cache import read_rows, write_rows
from stdev.pipelines.ayvae.pretrain.config import (
    MULTIPLIER,
    QUOTAS,
    RUN,
    SEED_WINDOWS,
    WINDOW,
    window_directory,
    write_json,
)
from stdev.pipelines.ayvae.scaling import DATA
from stdev.pipelines.h3_translator.pretrain.config import area_class_of
from stdev.training.run_paths import data_run_paths


def prepare(run: str, count: int = SEED_WINDOWS) -> None:
    paths = data_run_paths(run)
    paths.create()
    if (paths.root / "initialized.json").is_file():
        return
    pools = defaultdict(list)
    if (DATA / "pool_7.jsonl").is_file():
        for index in range(8):
            for row in read_rows(DATA / f"pool_{index}.jsonl"):
                area = int(area_class_of(row.width, row.height).name.split("_")[-1])
                pools[row.name, area].append(row)
    generator = random.Random(27139)
    for rows in pools.values():
        generator.shuffle(rows)
    for index in range(count if pools else 0):
        rows = []
        for source, quotas in QUOTAS.items():
            for bucket, units in enumerate(quotas):
                rows.extend(pools[source, bucket].pop() for _ in range(units * MULTIPLIER))
        assert len(rows) == WINDOW and len({r.digest for r in rows}) == WINDOW
        directory = window_directory(paths, index)
        if directory.exists():
            continue
        for row in rows:
            if not (DATA / row.name / (row.digest + ".safetensors")).is_file():
                raise FileNotFoundError(row.digest)
        temporary = paths.cache / f".seed_{index}"
        temporary.mkdir(exist_ok=True)
        write_rows(temporary / "rows.jsonl", rows)
        (temporary / "seed").touch()
        temporary.rename(directory)
        print("initial window", index, len(rows), sum(r.tokens for r in rows), flush=True)
    write_json(paths.root / "initialized.json", dict(seed_windows=count if pools else 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-run-name", default=RUN)
    arguments = parser.parse_args()
    prepare(arguments.data_run_name)
