"""Render aligned teacher RGB and PCA targets for the first 8,192 frozen-encoder examples."""

import argparse
import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from cache_ar09_distillation import (
    BATCH,
    CACHE,
    PCA,
    SHARD,
    TEACHER,
    Teacher,
    file_digest,
    write_json,
)

COUNT = 8192
OUTPUT = CACHE / "matched8192"
ARCHIVE = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "distill" / "cache"
SHAPES = dict(
    rgb=(1024, 1024, 3),
    features0=(128, 128, 96),
    features1=(256, 256, 48),
    features2=(512, 512, 24),
)


def state() -> dict:
    prior = json.loads((CACHE / "manifest.json").read_text())
    source = prior["source"]
    metrics = TEACHER.statistics()
    assert (
        source["vae"] == metrics["identity"]["weights"]
        and source["pixels"] == metrics["training_pixels"]
    )
    assert prior["projection"] == file_digest(PCA)
    assert COUNT == 8192 and COUNT % SHARD == 0 and SHARD % BATCH == 0
    assert COUNT == np.linspace(8192, 49690, 24).round().astype(int).min()
    return dict(
        count=COUNT,
        shard=SHARD,
        batch=BATCH,
        pixel_digest=source["pixels"],
        teacher=source["vae"],
        projection=prior["projection"],
        shapes={k: list(v) for k, v in SHAPES.items()},
    )


def digest_high() -> str:
    high, _ = TEACHER.maps(False)
    return hashlib.sha256(high[:COUNT]).hexdigest()


def verify_record(index: int, identity: dict) -> dict:
    folder = OUTPUT / f"{index:03d}"
    record = json.loads((folder / "record.json").read_text())
    assert record["identity"] == identity and record["index"] == index
    assert set(record["hashes"]) == set(SHAPES)
    for name, shape in SHAPES.items():
        path = folder / f"{name}.npy"
        saved = np.load(path, mmap_mode="r")
        assert saved.shape == (SHARD, *shape)
        assert saved.dtype == (np.uint8 if name == "rgb" else np.int8)
        assert record["hashes"][name] == file_digest(path)
    return record


def compare_previous() -> dict:
    earlier = json.loads((CACHE / "manifest.json").read_text())
    pairs = [(i, j) for i, j in enumerate(earlier["source"]["indices"]) if j < COUNT]
    assert len(pairs) > 500

    def check(pair: tuple[int, int]) -> list[tuple[int, int]]:
        old, new = pair
        differences = []
        for key in SHAPES:
            left = np.load(CACHE / f"{old // SHARD:03d}" / f"real_{key}.npy", mmap_mode="r")[
                old % SHARD
            ]
            right = np.load(OUTPUT / f"{new // SHARD:03d}" / f"{key}.npy", mmap_mode="r")[
                new % SHARD
            ]
            mask = left != right
            delta = np.abs(left[mask].astype(np.int16) - right[mask].astype(np.int16))
            differences.append((int(mask.sum()), int(delta.max(initial=0))))
        return differences

    with ThreadPoolExecutor(5) as pool:
        changes = np.array(list(pool.map(check, pairs)))
    counts = changes[:, :, 0].sum(0)
    maximum = changes[:, :, 1].max(0)
    total = np.array([np.prod(shape) * len(pairs) for shape in SHAPES.values()])
    print("repeat targets", len(pairs), counts, maximum, total, flush=True)
    assert counts[0] == 0 and max(maximum[1:]) <= 1
    return dict(
        shared=len(pairs),
        disagreements=counts.tolist(),
        maximum=maximum.tolist(),
        elements=total.tolist(),
    )


def seal(identity: dict) -> None:
    with ThreadPoolExecutor(6) as pool:
        shards = list(pool.map(lambda i: verify_record(i, identity), range(COUNT // SHARD)))
    actual = compare_previous()
    result = dict(identity=identity, shards=shards, comparison=actual, means=digest_high())
    ARCHIVE.mkdir(exist_ok=True, parents=True)
    write_json(OUTPUT / "manifest.json", result)
    write_json(ARCHIVE / "matched8192.json", result)
    print("sealed", len(shards), file_digest(OUTPUT / "manifest.json"), result["means"], flush=True)


def build(rank: int, world: int, smoke: bool, identity: dict) -> None:
    high, _ = TEACHER.maps(False)
    model = Teacher()
    stored = torch.load(PCA, weights_only=True, map_location="cuda")
    assert stored["source"] == json.loads((CACHE / "manifest.json").read_text())["source"]
    basis = stored["projection"]
    clock = time.monotonic()
    for index in range(rank, COUNT // SHARD, world):
        folder = OUTPUT / f"{index:03d}"
        if (folder / "record.json").exists() and not smoke:
            verify_record(index, identity)
            continue
        if not smoke:
            folder.mkdir(exist_ok=True, parents=True)
        files = {}
        for offset in range(0, SHARD, BATCH):
            start = index * SHARD + offset
            z = torch.from_numpy(high[start : start + BATCH]).cuda().float()
            data = model.targets(z, basis)
            assert np.array_equal(data["codes"].transpose(0, 3, 1, 2), high[start : start + BATCH])
            for name, shape in SHAPES.items():
                part = data[name]
                assert part.shape == (BATCH, *shape)
                if smoke:
                    assert part.std() > 2.0
                    print(name, part.shape, part.dtype, round(float(part.std()), 3), flush=True)
                    continue
                if offset == 0:
                    files[name] = np.lib.format.open_memmap(
                        folder / f"{name}.npy", mode="w+", shape=(SHARD, *shape), dtype=part.dtype
                    )
                files[name][offset : offset + BATCH] = part
            if smoke:
                return
        for array in files.values():
            array.flush()
        hashes = {key: file_digest(folder / (key + ".npy")) for key in SHAPES}
        write_json(folder / "record.json", dict(index=index, identity=identity, hashes=hashes))
        print(rank, index, round(time.monotonic() - clock, 2), flush=True)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("size", "check", "build", "seal"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    args = parser.parse_args()
    assert 0 <= args.rank < args.world
    identity = state()
    if args.action == "size":
        needed = sum(int(np.prod(shape)) for shape in SHAPES.values()) * COUNT
        free = shutil.disk_usage(CACHE).free
        print(identity, round(needed / 2**30, 3), round(free / 2**30, 3), flush=True)
        if not OUTPUT.exists() and free < needed + 2**30:
            raise OSError("Insufficient space for full-frame teacher targets")
    elif args.action == "seal":
        seal(identity)
    else:
        build(args.rank, args.world, args.action == "check", identity)


if __name__ == "__main__":
    main()
