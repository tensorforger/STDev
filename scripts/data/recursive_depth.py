"""Aligned three- and four-step inputs from the unchanged AR13 1024² frames."""

import argparse
import fcntl
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_ar13_translations import FrozenAy, Translation, digest, freeze, initial_translator
from encode_ar13 import ANCHORS, AXIS, HOLDOUT, Native, cache, filename
from inputs import TRAIN

ROOTS = {"axis": AXIS, "holdout": HOLDOUT, "training": TRAIN, "photos": TRAIN / "photos"}
COUNTS = {"axis": 1000, "holdout": 1000, "training": 8192, "photos": 19957}


def shrink(split: str, size: int) -> Path:
    """Halve the exact preceding byte image and verify alignment of any existing views."""
    folder = ROOTS[split]
    stem = "1024" if split == "training" else "rgb"
    path = filename(folder, stem, size)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        images = np.load(filename(folder, stem, size * 2), mmap_mode="r")
        count = COUNTS[split]
        shape = count, size, size, 3
        if images.shape != (count, 2 * size, 2 * size, 3) or images.dtype != np.uint8:
            raise ValueError((path, images.shape))
        pending = path.with_suffix(".pending")
        verify = path.exists()
        if verify:
            results = np.load(path, mmap_mode="r")
            if results.shape != shape or results.dtype != np.uint8:
                raise ValueError((path, results.shape))
        else:
            results = np.lib.format.open_memmap(pending, "w+", np.uint8, shape)
        for index, image in enumerate(images):
            low = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
            if verify:
                if not np.array_equal(results[index], low):
                    raise ValueError((path, index))
            else:
                results[index] = low
        if not verify:
            results.flush()
            pending.replace(path)
        print(split, results.shape, hashlib.sha256(results).hexdigest(), flush=True)
    return path


def encode(source: str, split: str, size: int, codec: Native, images: Path) -> Path:
    """Compute and verify means with the native encoder for one split and scale."""
    suffix = "_1024" if split == "training" else ""
    dest = filename(ROOTS[split], source + suffix, size)
    cache(codec, images, dest, 8)
    info = json.loads(dest.with_suffix(".json").read_text())
    if info["source"] != images.name or info["sha256"] != digest_array(images):
        raise ValueError((images, dest))
    if info["outputs"][0] != COUNTS[split]:
        raise ValueError(info)
    return dest


def digest_array(path: Path) -> str:
    return hashlib.sha256(np.load(path, mmap_mode="r")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", choices=ROOTS, default=list(ROOTS))
    parser.add_argument("--sources", nargs="+", choices=ANCHORS)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--seed", type=int, default=31317)
    args = parser.parse_args()
    if not args.prepare and not args.sources:
        parser.error("Choose --prepare and/or --sources")
    cv2.setNumThreads(1)
    images = {
        (split, size): shrink(split, size)
        if args.prepare
        else filename(ROOTS[split], "1024" if split == "training" else "rgb", size)
        for split in args.splits
        for size in (128, 64)
    }
    for source in args.sources or []:
        codec = Native(source)
        inputs = {
            (split, size): encode(source, split, size, codec, pixels)
            for (split, size), pixels in images.items()
        }
        del codec
        torch.cuda.empty_cache()
        if source == "ay":
            continue
        weights = initial_translator(source, 1)
        fingerprint = digest(weights)
        translator = Translation(weights)
        ay = FrozenAy()
        for (split, size), original in inputs.items():
            if split not in ("training", "photos"):
                continue
            if original.parent not in (TRAIN, TRAIN / "photos"):
                raise ValueError(original)
            dest = original.with_name("deep_" + original.name)
            freeze(translator, ay, original, dest, args.seed + size, fingerprint, COUNTS[split])
        del translator, ay
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
