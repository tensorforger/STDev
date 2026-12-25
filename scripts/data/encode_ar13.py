"""Prepare matched inputs at three scales for Steppe-AyVAE-Recursive."""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "research/ar13_recursive"))
from inputs import ALL, ANCHORS, AXIS, HOLDOUT, ORIGINAL, Native, filename


def prepare(root: Path) -> None:
    """Verify reference order and derive the 512 and 256 routes without a new crop."""
    root.mkdir(exist_ok=True, parents=True)
    if root == AXIS:
        for name in ("manifest.json", "ground_truth", "low_resolution", "rgb.npy"):
            link = AXIS / name
            if not link.exists():
                link.symlink_to((ORIGINAL / name).relative_to(AXIS, walk_up=True))
            assert link.samefile(ORIGINAL / name)
        for name, key in (("flux2", "flux"), ("h3image", "h3")):
            target = filename(AXIS, name, 1024)
            prior = AXIS.parent / "axis_v1_1k_taiga" / f"{key}.npy"
            if prior.exists() and not target.exists():
                target.symlink_to(prior.relative_to(AXIS, walk_up=True))
    pixels = np.load(root / "rgb.npy", mmap_mode="r")
    digest = hashlib.sha256(pixels).hexdigest()
    expected = (
        "94ccf7f80e4378a952aea5f0560eb75e7b1d4bc7f4d0ab00ccf1519ab660413b"
        if root == AXIS
        else "beea2ac6df1e3bab34a6baf89cc2d1b3f478213e0a8b37ae845e9caf5b8e43f7"
    )
    if digest != expected:
        raise ValueError((digest, root))
    for size in (512, 256):
        path = filename(root, "rgb", size)
        if not path.exists():
            result = np.lib.format.open_memmap(
                path.with_suffix(".tmp"), "w+", np.uint8, (1000, size, size, 3)
            )

            def resize(index: int) -> None:
                result[index] = cv2.resize(
                    pixels[index], (size, size), interpolation=cv2.INTER_LINEAR
                )
                if size == 512 and root == AXIS:
                    image = cv2.imread(str(root / "low_resolution" / f"{index:04d}.png"))
                    assert np.array_equal(result[index], image[:, :, ::-1])

            with ThreadPoolExecutor(16) as pool:
                list(pool.map(resize, range(1000)))
            result.flush()
            path.with_suffix(".tmp").replace(path)
        pixels = np.load(path, mmap_mode="r")
    print("verified", root, digest, flush=True)


@torch.no_grad()
def cache(codec: Native, source: Path, destination: Path, batch: int) -> None:
    """Write a finite, ordered posterior mean cache and timing record atomically."""
    if destination.exists():
        return
    data = np.load(source, mmap_mode="r")
    begin = time.monotonic()
    path = destination.with_suffix(".tmp")
    torch.cuda.reset_peak_memory_stats()
    for start in range(0, len(data), batch):
        pixels = torch.tensor(data[start : start + batch], device="cuda").permute(0, 3, 1, 2)
        result = codec.encode(pixels.float().div_(255)).half().cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError((destination, start))
        if start == 0:
            outputs = np.lib.format.open_memmap(
                path, "w+", result.dtype, (len(data), *result.shape[1:])
            )
        outputs[start : start + batch] = result
    outputs.flush()
    record = dict(
        source=source.name,
        sha256=hashlib.sha256(data).hexdigest(),
        outputs=list(outputs.shape),
        dtype=str(outputs.dtype),
        seconds=time.monotonic() - begin,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    destination.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    path.replace(destination)
    print(destination.name, record, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--sources", nargs="+", choices=ALL)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root = HOLDOUT if args.holdout else AXIS
    if args.prepare:
        prepare(root)
    for name in args.sources or ():
        codec = Native(name)
        for size in (512, 256, 1024):
            if size == 256 and name not in ANCHORS:
                continue
            if size == 1024 and (name == "ay" or args.holdout):
                continue
            source = root / "rgb.npy" if size == 1024 else filename(root, "rgb", size)
            batch = {1024: 2, 512: 4, 256: 8}[size]
            cache(codec, source, filename(root, name, size), args.batch or batch)
        del codec
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
