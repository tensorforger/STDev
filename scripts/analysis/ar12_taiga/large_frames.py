"""Prepare real 4K inputs for the Taiga tiling diagnostics, separate from the Axis scores."""

import argparse
import hashlib
import json
import sys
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

DIRECTORY = BENCHMARK_DATA_DIRECTORY / "taiga_uhd"
REVISION = "2ab06f3da913268378cb348c88b8b361f60f114f"
SHARD = "data/train_x4-00191-of-00206.parquet"
COUNT = 16
UHD = (2160, 3840)


def source() -> Path:
    """Prefer the pinned shard already prefetched for the mixed training source."""
    folder = SOURCES_DIRECTORY / "ayvae_scaling" / "4klsdb"
    if not (folder / SHARD).exists():
        load_env_file()
        hf_hub_download(
            "SingleBicycle/4KLSDB", SHARD, repo_type="dataset", revision=REVISION, local_dir=folder
        )
    return folder / SHARD


def prepare() -> None:
    """Exclude training payloads and near matches to the main photo set before encoding."""
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    forbidden = set()
    for file in (TRAINING_DATA_DIRECTORY / "taiga_mix").glob("*/inputs.json"):
        forbidden.update(Path(path).stem for path in json.loads(file.read_text()))
    if len(forbidden) < 44000:
        raise ValueError("Expected four complete source lists")
    photos = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_20k"
    candidates = []
    seen = set()
    table = parquet.ParquetFile(source())
    for batch in table.iter_batches(16, columns=["hr"]):
        for record in batch.column("hr").to_pylist():
            payload = record["bytes"]
            digest = hashlib.sha256(payload).hexdigest()
            if digest in forbidden or digest in seen:
                continue
            image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            size = image.shape[:2]
            target = UHD if size[0] < size[1] else UHD[::-1]
            if min(size) < min(UHD) or max(size) < max(UHD):
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            crop = crop_maximal_rectangle(image, *target)
            if crop.std() < 20:
                continue
            square = crop_maximal_rectangle(image, 1024, 1024)
            candidates.append((digest, crop, thumbnail(square)))
            seen.add(digest)
        if all(
            sum(item[1].shape[:2] == size for item in candidates) >= 12 for size in (UHD, UHD[::-1])
        ):
            break
    signatures = np.stack([item[2] for item in candidates])
    signatures = np.concatenate((signatures, signatures[:, :, ::-1])).reshape(
        2 * len(candidates), -1
    )
    scores = np.zeros(len(signatures))
    paths = [photos / f"{i:03d}.npy" for i in range(32)]
    paths.append(BENCHMARK_DATA_DIRECTORY / "axis_v1_1k_taiga" / "rgb.npy")
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=12) as pool:
        for path in paths:
            images = np.load(path, mmap_mode="r")
            matrix = np.stack(list(pool.map(thumbnail, images))).reshape(len(images), -1)
            scores = np.maximum(scores, (signatures @ matrix.T).max(1))
    scores = scores.reshape(2, -1).max(0)
    entries = []
    used = []
    for size in (UHD, UHD[::-1]):
        count = 0
        for (digest, crop, signature), score in zip(candidates, scores, strict=True):
            if size != crop.shape[:2] or score >= 0.95:
                continue
            if any((prior * signature).sum() >= 0.95 for prior in used):
                continue
            filename = f"rgb_{len(entries):02d}.npy"
            np.save(DIRECTORY / filename, crop[None])
            used.append(signature)
            entries.append(
                dict(
                    path=filename,
                    source_sha256=digest,
                    sha256=hashlib.sha256(crop).hexdigest(),
                    height=size[0],
                    width=size[1],
                    similarity=score,
                )
            )
            count += 1
            if count == COUNT // 2:
                break
        if count != COUNT // 2:
            raise ValueError((size, count))
    (DIRECTORY / "manifest.json").write_text(json.dumps(entries, indent=2) + "\n")
    print(
        f"Saved {len(entries)} frames, maximum matching score {max(row['similarity'] for row in entries):.4f}"
    )


def encode(name: str) -> None:
    """Use the released encoders in stock geometry at the full image size, one frame per call."""
    import torch

    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "data"))
    from encode_ar12 import Encoder, images

    with torch.inference_mode():
        encoder = Encoder(name, axis=True)
        for item in json.loads((DIRECTORY / "manifest.json").read_text()):
            destination = DIRECTORY / item["path"].replace("rgb_", name + "_")
            if destination.exists():
                continue
            rgb = np.load(DIRECTORY / item["path"])
            if item["sha256"] != hashlib.sha256(rgb).hexdigest():
                raise ValueError(item["path"])
            means = encoder(images(rgb)).cpu().numpy()
            stride, channels = (8, 32) if name == "flux" else (16, 24)
            if (
                means.shape != (1, channels, item["height"] // stride, item["width"] // stride)
                or not np.isfinite(means).all()
            ):
                raise ValueError(means.shape)
            temporary = destination.with_suffix(".tmp.npy")
            np.save(temporary, means.astype(np.float32))
            temporary.replace(destination)
            print(
                destination.name, means.shape, torch.cuda.max_memory_allocated() / 2**30, flush=True
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("prepare", "h3", "flux"))
    task = parser.parse_args().task
    cv2.setNumThreads(1)
    if task == "prepare":
        prepare()
    else:
        encode(task)


if __name__ == "__main__":
    main()
