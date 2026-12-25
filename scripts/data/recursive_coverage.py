"""Fill missing resolutions for AR13 source encodings and supplementary three-pass tests."""

import argparse
import fcntl
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_ar13 import ALL, AXIS, HOLDOUT, Native, cache, filename
from inputs import TRAIN
from recursive_mix import TRANSPARENT


def eighth(dataset: Path) -> Path:
    """One more bilinear halving of the existing ordered 256² evaluation images."""
    if dataset not in (AXIS, HOLDOUT):
        raise ValueError(dataset)
    path = filename(dataset, "rgb", 128)
    with path.with_suffix(".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if not path.exists():
            images = np.load(filename(dataset, "rgb", 256), mmap_mode="r")
            if images.shape != (1000, 256, 256, 3) or images.dtype != np.uint8:
                raise ValueError(dataset)
            pending = path.with_suffix(".pending")
            resized = np.lib.format.open_memmap(pending, "w+", np.uint8, (1000, 128, 128, 3))
            for i, frame in enumerate(images):
                resized[i] = cv2.resize(frame, (128, 128), interpolation=cv2.INTER_LINEAR)
            resized.flush()
            pending.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", required=True, choices=ALL)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["axis"],
        choices=("axis", "holdout", "training", "axis8", "holdout8", "alpha4"),
    )
    args = parser.parse_args()
    for source in args.sources:
        codec = Native(source)
        if "alpha4" in args.stages:
            if source not in ("ay", "ming", "qwen"):
                raise ValueError(source)
            for folder in (TRANSPARENT, TRAIN):
                cache(
                    codec, filename(folder, "rgba", 128), filename(folder, source + "_rgba", 128), 8
                )
        for split, root in (("axis8", AXIS), ("holdout8", HOLDOUT)):
            if split in args.stages:
                cache(codec, eighth(root), filename(root, source, 128), 8)
        if "axis" in args.stages:
            cache(codec, filename(AXIS, "rgb", 256), filename(AXIS, source, 256), 8)
        if "holdout" in args.stages:
            for side in (512, 256, 1024):
                image = HOLDOUT / "rgb.npy" if side == 1024 else filename(HOLDOUT, "rgb", side)
                cache(codec, image, filename(HOLDOUT, source, side), 2048 // side)
        if "training" in args.stages:
            for height in (1024, 768, 512):
                scale = height // 4
                image = filename(TRAIN, str(height), scale)
                cache(codec, image, filename(TRAIN, f"{source}_{height}", scale), 12)
        del codec
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
