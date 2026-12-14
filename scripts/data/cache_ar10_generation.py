"""Derive the 128² generation task from the frozen AR10 foreground split, without new source sampling."""

import hashlib
import json
from pathlib import Path

import numpy as np

from stdev.paths import BENCHMARK_DATA_DIRECTORY, TRAINING_DATA_DIRECTORY

DATASET = "rgba_generation_v1"
LAYERS = "rgba_layers_v1"
CLASSES = ("text", "art", "cutout", "soft", "fur")
COUNTS = (384, 384, 160, 96, 160)
SELECTION = 7913


def reduce_pixels(batch: np.ndarray) -> np.ndarray:
    """Straight RGBA [N,256,256,4] uint8 to [N,128,128,4] with an exact 2× associated-color box."""
    samples = batch.astype(np.int32)
    samples[:, :, :, :3] *= samples[:, :, :, 3:]
    pooled = samples.reshape(len(batch), 128, 2, 128, 2, 4).sum(axis=(2, 4), dtype=np.int32)
    total = pooled[:, :, :, 3:]
    opacity = (total + 2) // 4
    rgb = np.where(opacity == 0, 128, (pooled[:, :, :, :3] + total // 2) // np.maximum(1, total))
    return np.concatenate([rgb, opacity], axis=3).astype(np.uint8)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(folder: Path, train: bool) -> None:
    output = folder / DATASET
    output.mkdir(exist_ok=True, parents=True)
    metadata = json.loads((folder / LAYERS / "manifest.json").read_text())
    values = np.load(folder / LAYERS / "rgba.npy", mmap_mode="r")
    assets = metadata["assets"]
    rng = np.random.default_rng(SELECTION)
    ids = []
    labels = []
    views = 4 if train else 2
    for label, (kind, count) in enumerate(zip(CLASSES, COUNTS, strict=True)):
        candidates = [i for i, row in enumerate(assets) if row["kind"] == kind]
        if train:
            selected = rng.choice(candidates, 8 * count, replace=False)
        else:
            assert len(candidates) == count
            selected = candidates
        ids.extend(int(i) for i in selected)
        labels.extend([label] * len(selected))
    assert len(set(ids)) == len(ids)
    path = output / "rgba.npy"
    array = np.lib.format.open_memmap(
        path.with_suffix(".tmp"), mode="w+", shape=(views, len(ids), 128, 128, 4), dtype=np.uint8
    )
    for start in range(0, len(ids), 32):
        indices = ids[start : start + 32]
        for view in range(views):
            array[view, start : start + len(indices)] = reduce_pixels(values[indices, view])
    array.flush()
    del array
    path.with_suffix(".tmp").replace(path)
    np.save(output / "labels.npy", np.array(labels, dtype=np.int64))
    manifest = dict(
        train=train,
        source=metadata["sha256"],
        sha256=digest(path),
        classes=CLASSES,
        counts=np.bincount(labels).tolist(),
        views=views,
        asset_indices=ids,
        seed=SELECTION,
        labels=digest(output / "labels.npy"),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(folder.name, len(ids), views, manifest["sha256"], manifest["counts"], flush=True)


if __name__ == "__main__":
    prepare(BENCHMARK_DATA_DIRECTORY, False)
    prepare(TRAINING_DATA_DIRECTORY, True)
