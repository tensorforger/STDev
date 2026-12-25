"""Recover registered 2048² supervision from the same screened photos, retaining every 1024² input."""

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as parquet

from stdev.data.image_tools import crop_maximal_rectangle
from stdev.paths import BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY, SOURCES_DIRECTORY
from stdev.pipelines.h3_translator.pretrain.corruption import large_crop_region
from stdev.pipelines.vae.producer import thumbnail

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from cache_ar13_translations import FrozenAy, Translation, digest, freeze, initial_translator
from inputs import ANCHORS, AXIS, HOLDOUT, TRAIN, filename
from taiga_mix import LIMIT, RAW, SHAPES, publish

DETAIL = BENCHMARK_DATA_DIRECTORY / "recursive_detail_4klsdb"
TRAIN_COUNT = 512
TEST_COUNT = 256


def verified_rgb(payload: bytes, key: str) -> np.ndarray:
    """Recover a file by its original digest with the exact OpenCV orientation convention."""
    if hashlib.sha256(payload).hexdigest() != key:
        raise ValueError(key)
    pixels = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)


def training_view(record: list) -> tuple[np.ndarray, np.ndarray] | None:
    """Reproduce the original Taiga crop, then resample precisely that region at twice the size."""
    _, _, x, y, key = record
    source = verified_rgb((RAW / "4klsdb" / "images" / f"{key}.bin").read_bytes(), key)
    rng = random.Random(key)
    h, w = source.shape[:2]
    shapes = [(a, b) if h <= w else (b, a) for a, b in SHAPES]
    shapes = [(a, b) for a, b in shapes if a <= h and b <= w]
    height, width = rng.choices(shapes, [(a * b) ** 0.9 for a, b in shapes])[0]
    region = large_crop_region(source, width, height, rng)
    if region.shape[0] < height * 2 or region.shape[1] < width * 2:
        return None

    def resample(scale: int) -> np.ndarray:
        image = cv2.resize(region, (width * scale, height * scale), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(
            image[y * scale : (y + 1024) * scale, x * scale : (x + 1024) * scale]
        )

    return resample(1), resample(2)


def training_rows(workers: ThreadPoolExecutor) -> Iterator[tuple[int, str, np.ndarray, np.ndarray]]:
    """Use the 2048-row AR13 training prefix with full native means. Exclude every test digest."""
    items = json.loads((TRAIN / "1024.json").read_text())[:2048]
    entries = json.loads((HOLDOUT / "manifest.json").read_text())["entries"]
    uhd = json.loads((BENCHMARK_DATA_DIRECTORY / "taiga_uhd/manifest.json").read_text())
    reserved = {r["source_sha256"] for r in entries + uhd}
    table = np.stack(
        [
            thumbnail(x)
            for folder in (AXIS, HOLDOUT)
            for x in np.load(folder / "rgb.npy", mmap_mode="r")
        ]
    )
    signatures = np.concatenate((table, table[:, :, ::-1])).reshape(-1, 1024)
    ids = [k for k, item in enumerate(items) if item[0].startswith("4klsdb/")]
    for start in range(0, len(ids), 16):
        block = ids[start : start + 16]
        rows = list(workers.map(training_view, [items[i] for i in block]))
        for i, frames in zip(block, rows, strict=True):
            key = items[i][-1]
            if key in reserved:
                raise ValueError(key)
            if frames is None:
                continue
            low, high = frames
            if (signatures @ thumbnail(high).ravel()).max() >= LIMIT:
                continue
            yield i, key, low, high


def evaluation_rows() -> Iterator[tuple[int, str, np.ndarray, np.ndarray]]:
    """Recover only the original held-out frames, in order, without writing to any training pool."""
    folder = SOURCES_DIRECTORY / "4klsdb_parquet/data"
    entries = json.loads((HOLDOUT / "manifest.json").read_text())["entries"]
    positions = {(r["shard"], r["row"]): (i, r["source_sha256"]) for i, r in enumerate(entries)}
    for shard in sorted({r["shard"] for r in entries}):
        offset = 0
        for batch in parquet.ParquetFile(folder / shard).iter_batches(16, columns=["hr"]):
            for local, record in enumerate(batch.column("hr").to_pylist()):
                if (shard, offset + local) not in positions:
                    continue
                i, key = positions[shard, offset + local]
                image = verified_rgb(record["bytes"], key)
                if min(image.shape[:2]) < 2048:
                    continue
                yield (
                    i,
                    key,
                    crop_maximal_rectangle(image, 1024, 1024),
                    crop_maximal_rectangle(image, 2048, 2048),
                )
            offset += batch.num_rows


def prepare(training: bool) -> dict:
    """Require exact agreement at 1024² and check the 2× projection before accepting any new crop."""
    folder = TRAIN if training else DETAIL
    count = TRAIN_COUNT if training else TEST_COUNT
    folder.mkdir(exist_ok=True, parents=True)
    path = filename(folder, "detail", 2048)
    record = path.with_suffix(".json")
    if record.exists() and path.exists():
        manifest = json.loads(record.read_text())
        pixels = np.load(path, mmap_mode="r")
        if len(pixels) != count or hashlib.sha256(pixels).hexdigest() != manifest["sha256"]:
            raise ValueError(path)
        return manifest
    reference = np.load(
        filename(TRAIN, "1024", 1024) if training else HOLDOUT / "rgb.npy", mmap_mode="r"
    )
    pending = path.with_suffix(".pending")
    output = np.lib.format.open_memmap(
        pending, mode="w+", dtype=np.uint8, shape=(count, 2048, 2048, 3)
    )
    rows = []
    with ThreadPoolExecutor(6) as workers:
        data = training_rows(workers) if training else evaluation_rows()
        for index, key, low, high in data:
            if not np.array_equal(reference[index], low) or high.shape != (2048, 2048, 3):
                raise ValueError((index, key, "unregistered reference"))
            delta = cv2.absdiff(low, cv2.resize(high, (1024, 1024), interpolation=cv2.INTER_AREA))
            if delta.max() > 2 or delta.mean() > 0.4:
                raise ValueError((index, key, delta.max(), delta.mean()))
            output[len(rows)] = high
            rows.append(
                dict(
                    row=index, source_sha256=key, mean=float(delta.mean()), maximum=int(delta.max())
                )
            )
            if len(rows) == count:
                break
    if len(rows) != count or len({r["source_sha256"] for r in rows}) != count:
        raise ValueError((folder, len(rows)))
    if sorted({r["row"] for r in rows}) != [r["row"] for r in rows]:
        raise ValueError("Rows out of order")
    output.flush()
    result = dict(sha256=hashlib.sha256(output).hexdigest(), training=training, rows=rows)
    publish(record, result)
    pending.replace(path)
    print(path, count, max(r["mean"] for r in rows), result["sha256"], flush=True)
    return result


def subset(manifest: dict) -> None:
    """Keep the registered 1024² codes and the approved released translation for each smaller input."""
    if not manifest["training"]:
        raise ValueError("Expected a training manifest")
    indices = [r["row"] for r in manifest["rows"]]
    audit = []
    for source in ANCHORS:
        for side in (1024, 512, 256, 128):
            prefix = "" if source == "ay" or side == 1024 else "deep_" if side == 128 else "broad_"
            original = filename(TRAIN, prefix + source + "_1024", side)
            path = filename(TRAIN, source + "_detail", side)
            source_data = np.load(original, mmap_mode="r")
            if prefix:
                key = json.loads(original.with_suffix(".json").read_text())["translator"]
                if key != digest(initial_translator(source, 1)):
                    raise ValueError(original)
            fresh = not path.exists()
            pending = path.with_suffix(".pending")
            shape = (TRAIN_COUNT, *source_data.shape[1:])
            sample = (
                np.lib.format.open_memmap(pending, mode="w+", shape=shape, dtype=np.float16)
                if fresh
                else np.load(path, mmap_mode="r")
            )
            if (
                sample.shape != shape
                or source_data.dtype != np.float16
                or sample.dtype != np.float16
            ):
                raise ValueError(path)
            for i, row in enumerate(indices):
                if fresh:
                    sample[i] = source_data[row]
                if (
                    not np.array_equal(sample[i], source_data[row])
                    or not np.isfinite(sample[i]).all()
                ):
                    raise ValueError((path, row))
            if fresh:
                sample.flush()
                pending.replace(path)
            audit.append(
                dict(
                    name=path.name, source=original.name, sha256=hashlib.sha256(sample).hexdigest()
                )
            )
            print(path.name, shape, flush=True)
    publish(TRAIN / "detail_codes.json", dict(target=manifest["sha256"], files=audit))


def translated(source: str) -> None:
    """Translate the approved full-size training rows with the unchanged released RF1 weights."""
    model = initial_translator(source, 1)
    inputs = filename(TRAIN, source + "_detail", 1024)
    output = filename(TRAIN, "large_" + source + "_detail", 1024)
    audit = json.loads((TRAIN / "detail_codes.json").read_text())
    expected = next(r for r in audit["files"] if r["name"] == inputs.name)
    if hashlib.sha256(np.load(inputs, mmap_mode="r")).hexdigest() != expected["sha256"]:
        raise ValueError(inputs)
    freeze(Translation(model), FrozenAy(), inputs, output, 32341, digest(model), TRAIN_COUNT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--translate", choices=ANCHORS[:-1], nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.training:
        subset(prepare(True))
    if args.holdout:
        prepare(False)
    for source in args.translate or ():
        translated(source)


if __name__ == "__main__":
    main()
