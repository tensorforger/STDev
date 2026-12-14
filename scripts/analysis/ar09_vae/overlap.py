"""Audit exact and approximate matches between the AR09 training cache and Axis 1k."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_CACHE_DIRECTORY,
    DEV_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

DATA = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k"
REFERENCE = BENCHMARK_CACHE_DIRECTORY / "axis_v1_1k_flux2_2x" / "rgb.npy"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "overlap"


def describe(path: Path) -> tuple[list[str], np.ndarray]:
    """Hash 1024² RGB uint8 cached rows and return [N,32,32,3] area-resized thumbnails."""
    pixels = np.load(path, mmap_mode="r")
    assert pixels.shape[1:] == (1024, 1024, 3) and pixels.dtype == np.uint8
    digests = []
    thumbs = []
    for row in pixels:
        digests.append(hashlib.sha256(row).hexdigest())
        thumbs.append(cv2.resize(row, (32, 32), interpolation=cv2.INTER_AREA))
    return digests, np.stack(thumbs)


def signatures(pixels: np.ndarray) -> torch.Tensor:
    """[N,32,32,3] RGB byte values to mean-centered luminance unit vectors [N,1024]."""
    gray = torch.from_numpy(pixels).float().reshape(-1, 1024, 3) @ torch.tensor(
        [0.2126, 0.7152, 0.0722]
    )
    return functional.normalize(gray - gray.mean(1, keepdim=True), dim=1)


def sheet(shards: list[Path], records: list[dict]) -> None:
    axis = np.load(REFERENCE, mmap_mode="r")
    canvas = Image.new("RGB", (1620, 1017), "#F6F8FB")
    draw = ImageDraw.Draw(canvas)
    normal = ImageFont.truetype("DejaVuSans.ttf", 15)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    draw.text((20, 16), "Closest 4KLSDB crops to Axis v1 1k", font=bold, fill="#182F49")
    draw.text(
        (20, 54),
        "Left is Axis. Right is a training image, mirrored if that gives a higher score. Sorted by normalized correlation of 32 × 32 luminance.",
        font=normal,
        fill="#465F78",
    )
    for idx, record in enumerate(records[:16]):
        y = 90 + 230 * (idx // 4)
        x = 20 + 396 * (idx % 4)
        file = record["train"]
        number, offset = divmod(record["index"], 629)
        sample = np.load(shards[number], mmap_mode="r")[offset]
        left = Image.fromarray(axis[record["axis"]])
        right = Image.fromarray(sample[:, ::-1] if record["flip"] else sample)
        draw.text(
            (x, y),
            f"#{record['axis']:04d}    /    {file}    /    {record['score']:.4f}",
            font=normal,
            fill="#182F49",
        )
        canvas.paste(left.resize((191, 191), Image.Resampling.LANCZOS), (x, y + 23))
        canvas.paste(right.resize((191, 191), Image.Resampling.LANCZOS), (x + 194, y + 23))
    path = DEV_DIRECTORY / "ar09_vae" / "images" / "axis-overlap.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    print(path)


def main() -> None:
    cv2.setNumThreads(1)
    shards = sorted(DATA.glob("*.npy"))
    names = json.loads((DATA / "manifest.json").read_text())
    assert len(shards) == 79 and len(names) == 49691
    OUTPUT.mkdir(parents=True, exist_ok=True)
    val_hash, val_thumbs = describe(REFERENCE)
    assert len(val_hash) == 1000
    with ThreadPoolExecutor(max_workers=6) as pool:
        groups = list(pool.map(describe, shards))
    train_hash = [key for group, _ in groups for key in group]
    train_thumbs = np.concatenate([thumbs for _, thumbs in groups])
    assert len(train_hash) == len(train_thumbs) == len(names)
    train = signatures(train_thumbs)
    valid = signatures(val_thumbs)
    similar = train @ valid.T
    flipped = train.reshape(len(train), 32, 32).flip(-1).flatten(1) @ valid.T
    scores, neighbors = torch.maximum(similar, flipped).max(0)
    records = []
    for axis in scores.argsort(descending=True).tolist():
        index = int(neighbors[axis])
        records.append(
            dict(
                axis=axis,
                index=index,
                train=names[index],
                score=float(scores[axis]),
                flip=bool(flipped[index, axis] > similar[index, axis]),
            )
        )
    shared = set(train_hash) & set(val_hash)
    limits = [0.9, 0.95, 0.98, 0.99, 0.999]
    report = dict(
        train=len(names),
        axis=len(val_hash),
        duplicate_train_rows=len(train_hash) - len(set(train_hash)),
        duplicate_axis_rows=len(val_hash) - len(set(val_hash)),
        same_rgb=len(shared),
        exact=[
            dict(axis=i, train=names[train_hash.index(v)])
            for i, v in enumerate(val_hash)
            if v in shared
        ],
        above={str(k): int((scores >= k).sum()) for k in limits},
    )
    print(report)
    print(records[:5])
    sheet(shards, records)
    (OUTPUT / "axis.json").write_text(
        json.dumps(dict(**report, neighbors=records), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
