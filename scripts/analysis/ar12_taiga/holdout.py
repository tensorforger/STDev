"""Reserve a second 1,000-photo set for a single check after Taiga model selection."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as parquet
from huggingface_hub import hf_hub_download

from stdev.data.image_tools import crop_maximal_rectangle
from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    REPOSITORY_ROOT,
    SOURCES_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)
from stdev.pipelines.vae.producer import thumbnail
from stdev.storage.environment import load_env_file

ROOT = BENCHMARK_DATA_DIRECTORY / "taiga_holdout_4klsdb_1k"
REVISION = "2ab06f3da913268378cb348c88b8b361f60f114f"
FILES = [f"data/train_x4-{i:05d}-of-00206.parquet" for i in (201, 203)]
COUNT = 1000
LIMIT = 0.95


def fetch(path: str) -> Path:
    return Path(
        hf_hub_download(
            "SingleBicycle/4KLSDB",
            path,
            repo_type="dataset",
            revision=REVISION,
            local_dir=SOURCES_DIRECTORY / "4klsdb_parquet",
        )
    )


def forbidden() -> set[str]:
    """Exclude exact source payloads from the mixed training pool and 4K diagnostic."""
    items = set()
    for file in (TRAINING_DATA_DIRECTORY / "taiga_mix").glob("*/inputs.json"):
        items.update(Path(value).stem for value in json.loads(file.read_text()))
    if len(items) < 44000:
        raise RuntimeError("Finish mixed-source preparation first")
    other = BENCHMARK_DATA_DIRECTORY / "taiga_uhd" / "manifest.json"
    items.update(item["source_sha256"] for item in json.loads(other.read_text()))
    return items


def prepare_reference(workers: ThreadPoolExecutor) -> np.ndarray:
    """Represent every AR12 training frame, the 4KLSDB tail and all Axis frames as thumbnails."""
    training = TRAINING_DATA_DIRECTORY
    mixture = training / "taiga_mix"
    paths = [training / "rgb_4klsdb_20k" / f"{i:03d}.npy" for i in range(32)]
    paths.extend(
        mixture / record["path"] for record in json.loads((mixture / "index.json").read_text())
    )
    paths.append(BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_taiga" / "rgb.npy")
    references = []
    for path in paths:
        photos = np.load(path, mmap_mode="r")
        references.extend(workers.map(thumbnail, photos))
    matrix = np.stack(references)
    print(len(matrix), "reference thumbnails", flush=True)
    return matrix.reshape(len(matrix), -1)


def crop(payload: bytes) -> tuple[str, np.ndarray]:
    """Return the original file digest and the standard 1024² centered RGB target."""
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2]) < 1024:
        raise ValueError("Invalid 4KLSDB record")
    square = crop_maximal_rectangle(image, 1024, 1024)
    return hashlib.sha256(payload).hexdigest(), cv2.cvtColor(square, cv2.COLOR_BGR2RGB)


def save(item: tuple[str, np.ndarray]) -> None:
    name, pixels = item
    path = ROOT / "ground_truth" / f"{name}.png"
    if not cv2.imwrite(str(path), pixels[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(path)


def make_split(paths: list[Path]) -> None:
    """Choose the first 1,000 eligible records in shard order, before any decoding trials."""
    if (ROOT / "manifest.json").exists():
        raise FileExistsError("The holdout is already frozen")
    (ROOT / "ground_truth").mkdir(parents=True, exist_ok=True)
    candidate_path = ROOT / "rgb.tmp.npy"
    images = np.lib.format.open_memmap(
        candidate_path, mode="w+", shape=(COUNT, 1024, 1024, 3), dtype=np.uint8
    )
    used = forbidden()
    accepted = np.zeros((COUNT, 1024), dtype=np.float32)
    entries = []
    with ThreadPoolExecutor(max_workers=10) as workers:
        reference = prepare_reference(workers)
        for path in paths:
            position = 0
            for batch in parquet.ParquetFile(path).iter_batches(32, columns=["hr"]):
                rows = list(
                    workers.map(crop, [item["bytes"] for item in batch.column("hr").to_pylist()])
                )
                normalized = np.stack([thumbnail(image) for _, image in rows])
                doubled = np.stack((normalized, normalized[:, :, ::-1]), axis=1).reshape(
                    len(rows), 2, -1
                )
                nearest = (
                    (doubled.reshape(len(rows) * 2, -1) @ reference.T).reshape(len(rows), -1).max(1)
                )
                writing = []
                for i, (digest, image) in enumerate(rows):
                    if digest in used or nearest[i] >= LIMIT or image.std() < 1:
                        continue
                    index = len(entries)
                    if index and np.max(doubled[i] @ accepted[:index].T) >= LIMIT:
                        continue
                    accepted[index] = doubled[i, 0]
                    used.add(digest)
                    images[index] = image
                    writing.append((f"{index:04d}", image))
                    entries.append(
                        dict(
                            shard=path.name,
                            row=position + i,
                            source_sha256=digest,
                            similarity=float(nearest[i]),
                        )
                    )
                    if len(entries) == COUNT:
                        break
                list(workers.map(save, writing))
                position += len(rows)
                if len(entries) == COUNT:
                    break
            print(path.name, len(entries), flush=True)
            if len(entries) == COUNT:
                break
    if len(entries) != COUNT:
        raise ValueError(len(entries))
    images.flush()
    shape = images.shape
    digest = hashlib.sha256(images).hexdigest()
    del images
    candidate_path.replace(ROOT / "rgb.npy")
    manifest = dict(
        revision=REVISION,
        sha256=digest,
        shape=list(shape),
        sample_names=[f"{i:04d}" for i in range(COUNT)],
        entries=entries,
    )
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        "frozen",
        digest,
        "max similarity",
        max(entry["similarity"] for entry in entries),
        flush=True,
    )


def encode(name: str) -> None:
    """Use the native encoders and FP32 storage as for the main evaluation split."""
    import torch

    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
    from encode_ar12 import Encoder, images

    targets = np.load(ROOT / "rgb.npy", mmap_mode="r")
    manifest = json.loads((ROOT / "manifest.json").read_text())
    if len(targets) != COUNT or hashlib.sha256(targets).hexdigest() != manifest["sha256"]:
        raise ValueError(ROOT)
    path = ROOT / f"{name}.npy"
    if path.exists():
        raise FileExistsError(path)
    with torch.inference_mode():
        encoder = Encoder(name, axis=True)
        temporary = path.with_suffix(".tmp.npy")
        for start in range(0, COUNT, 4):
            latents = encoder(images(targets[start : start + 4])).cpu().numpy()
            if not np.isfinite(latents).all():
                raise ValueError(start)
            if start == 0:
                storage = np.lib.format.open_memmap(
                    temporary, "w+", np.float32, (COUNT, *latents.shape[1:])
                )
            storage[start : start + 4] = latents
        storage.flush()
        print(name, storage.shape, hashlib.sha256(storage).hexdigest(), flush=True)
        del storage
        temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("prepare", "h3", "flux"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.task == "prepare":
        load_env_file()
        with ThreadPoolExecutor(max_workers=2) as workers:
            paths = list(workers.map(fetch, FILES))
        make_split(paths)
    else:
        encode(args.task)


if __name__ == "__main__":
    main()
