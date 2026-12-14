"""Create reproducible native-detail and fitted RGBA crops from disjoint foreground pools."""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from stdev.paths import BENCHMARK_DATA_DIRECTORY, TRAINING_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from index_ar10 import INDEX, ROOT, decode

DATASET = "rgba_layers_v1"
SIZE = 256
SEED = 17529


def resize(image: np.ndarray, scale: float) -> np.ndarray:
    """Downsample [H,W,4] straight RGBA bytes with associated color, preserve native byte alpha."""
    if scale >= 0.9999:
        return image
    height, width = image.shape[:2]
    packed = image.astype(np.float32)
    packed[:, :, :3] *= packed[:, :, 3:] / 255.0
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    out = cv2.resize(packed, size, interpolation=cv2.INTER_AREA)
    out[:, :, :3] *= 255.0 / np.maximum(out[:, :, 3:], 0.0001)
    return np.rint(out).clip(0, 255).astype(np.uint8)


def make_view(
    source: np.ndarray, number: int, example: int, train: bool
) -> tuple[np.ndarray, dict]:
    """Fit or detail crop from [H,W,4] to [256,256,4] straight RGBA uint8, neutral hidden color."""
    rng = np.random.default_rng([SEED, train, example, number])
    longest = max(source.shape[:2])
    if number == 0:
        edge = int(rng.integers(192, 251)) if train else 236
    elif number == 1:
        edge = longest
    else:
        edge = int(np.exp(rng.uniform(np.log(270), np.log(850))))
    scale = min(1.0, edge / longest)
    image = resize(source, scale)
    dims = np.array(image.shape[:2])
    alpha = image[:, :, 3]
    if number == 0 or longest <= SIZE:
        center = dims // 2
    else:
        boundary = cv2.morphologyEx(alpha, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        indices = np.flatnonzero(boundary > 12)
        if not len(indices):
            indices = np.flatnonzero(alpha > 0)
        if not len(indices):
            raise ValueError(f"No visible pixels at {example}, {number}")
        center = np.array(np.unravel_index(rng.choice(indices), alpha.shape))
    shift = rng.integers(-56, 57, size=2) if train else np.zeros(2, dtype=int)
    start = np.clip(
        center - SIZE // 2 + shift, np.minimum(dims - SIZE, 0), np.maximum(dims - SIZE, 0)
    )
    y, x = np.maximum(start, 0)
    top, left = np.maximum(-start, 0)
    crop = image[y : y + SIZE, x : x + SIZE]
    out = np.zeros((SIZE, SIZE, 4), np.uint8)
    out[top : top + len(crop), left : left + crop.shape[1]] = crop
    out[out[:, :, 3] == 0, :3] = 128
    return out, dict(
        scale=scale,
        offset=start.tolist(),
        partial=int(np.count_nonzero((out[:, :, 3] > 0) & (out[:, :, 3] < 255))),
        coverage=float(out[:, :, 3].mean() / 255.0),
    )


def render(task: tuple[int, dict, int, bool]) -> tuple[int, np.ndarray, list[dict]]:
    """Render one source into [V,256,256,4] RGBA uint8 views with their crop metadata."""
    index, row, count, train = task
    cv2.setNumThreads(1)
    path = INDEX / row["file"]
    stored = path.read_bytes()
    assert hashlib.sha256(stored).hexdigest() == row["rgb_sha"]
    if row["trusted"]:
        image = cv2.cvtColor(decode(stored), cv2.COLOR_BGRA2RGBA)
    else:
        rgb = decode(stored, cv2.IMREAD_COLOR)[:, :, ::-1]
        alpha = decode(path.with_suffix(".alpha").read_bytes(), cv2.IMREAD_GRAYSCALE)
        image = np.dstack((rgb, alpha))
    x, y, width, height = row["bbox"]
    source = image[y : y + height, x : x + width].copy()
    assert hashlib.sha256(source[:, :, 3].tobytes()).hexdigest() == row["alpha_sha"]
    views, records = zip(
        *(make_view(source, view, index, train) for view in range(count)), strict=True
    )
    return index, np.stack(views), list(records)


def prepare(train: bool) -> None:
    name = "train" if train else "test"
    data = (TRAINING_DATA_DIRECTORY if train else BENCHMARK_DATA_DIRECTORY) / DATASET
    data.mkdir(exist_ok=True, parents=True)
    source = ROOT / f"{name}.json"
    records = json.loads(source.read_text())
    count = 4 if train else 2
    path = data / "rgba.npy"
    views = np.lib.format.open_memmap(
        path.with_suffix(".tmp"),
        mode="w+",
        shape=(len(records), count, SIZE, SIZE, 4),
        dtype=np.uint8,
    )
    with ProcessPoolExecutor(20) as pool:
        for index, pixels, metadata in pool.map(
            render, ((i, row, count, train) for i, row in enumerate(records)), chunksize=4
        ):
            views[index] = pixels
            records[index]["views"] = metadata
    views.flush()
    del views
    path.with_suffix(".tmp").replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    stats = np.array([[view["coverage"] for view in row["views"]] for row in records])
    details = dict(
        name=name,
        seed=SEED,
        sha256=digest,
        count=len(records),
        views=count,
        minimum=float(stats.min()),
        maximum=float(stats.max()),
        mean=float(stats.mean()),
        empty=int((stats == 0).sum()),
        opaque=int((stats == 1).sum()),
        source=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    print(details, flush=True)
    (data / "manifest.json").write_text(json.dumps(dict(**details, assets=records), sort_keys=True))


def main() -> None:
    prepare(False)
    prepare(True)


if __name__ == "__main__":
    main()
