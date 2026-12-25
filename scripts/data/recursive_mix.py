"""Establish a deterministic AR13 subset using only screened AR12 rows, with separate Prism evaluation."""

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from stdev.paths import BENCHMARK_DATA_DIRECTORY, REPOSITORY_ROOT, SOURCES_DIRECTORY
from stdev.pipelines.ayvae.translator_crops import prepare_rgba

sys.path.insert(0, str(REPOSITORY_ROOT / "research/ar13_recursive"))
from inputs import MIX, TRAIN, filename

COUNTS = {
    1024: (3000, 5000, 192, 0),
    768: (1200, 1304, 1592, 0),
    512: (512, 1024, 1536, 1024),
}
DOMAINS = ("4klsdb", "relaion", "danbooru", "prism")
TRANSPARENT = BENCHMARK_DATA_DIRECTORY / "prism_recursive_256"


@lru_cache(maxsize=800)
def array(name: str) -> np.ndarray:
    return np.load(MIX / name, mmap_mode="r")


def select() -> dict[str, list]:
    """Use unique payloads for train and validation and never sample unscreened shard rows."""
    rng = random.Random(1307)
    rows = defaultdict(list)
    seen = set()
    shards = json.loads((MIX / "index.json").read_text())
    for shard in shards:
        path = shard["path"]
        side = min(shard["height"], shard["width"])
        keys = json.loads((MIX / path).with_suffix(".json").read_text())
        for index in shard["rows"]:
            if keys[index] in seen:
                continue
            seen.add(keys[index])
            x = rng.randrange(shard["width"] - side + 1)
            y = rng.randrange(shard["height"] - side + 1)
            rows[side, path.split("/")[0]].append((path, index, x, y, keys[index]))
    subsets = {}
    for side, counts in COUNTS.items():
        selected = []
        for name, count in zip(DOMAINS, counts, strict=True):
            candidates = rows[side, name]
            rng.shuffle(candidates)
            if len(candidates) < count:
                raise ValueError((side, name, len(candidates)))
            selected.extend(candidates[:count])
            del candidates[:count]
        rng.shuffle(selected)
        subsets[str(side)] = selected
    prism = rows[512, "prism"]
    subsets["rgba"] = [r[-1] for r in prism[:2048]]
    subsets["validation"] = [r[-1] for r in prism[2048:2304]]
    assert len(subsets["validation"]) == 256
    return subsets


def write(path: Path, payload: object) -> None:
    data = json.dumps(payload, indent=2) + "\n"
    if path.exists() and path.read_text() != data:
        raise ValueError(path)
    path.write_text(data)


def prepare(side: int, items: list, root: Path = TRAIN) -> None:
    """Precompute the two smaller resolutions. Keep the original RGB as indexed views."""
    rgba = isinstance(items[0], str)
    root.mkdir(parents=True, exist_ok=True)
    label = "rgba" if rgba else str(side)
    write(root / f"{label}.json", items)
    levels = (side, side // 2, side // 4) if rgba else (side // 2, side // 4)
    files = {s: filename(root, label, s) for s in levels}
    if all(p.exists() for p in files.values()):
        return
    outputs = {
        s: np.lib.format.open_memmap(
            p.with_suffix(".partial"), "w+", np.uint8, (len(items), s, s, 4 if rgba else 3)
        )
        for s, p in files.items()
    }

    def convert(index: int) -> None:
        if rgba:
            path = SOURCES_DIRECTORY / "ayvae_scaling/prism/images" / f"{items[index]}.bin"
            if hashlib.sha256(path.read_bytes()).hexdigest() != items[index]:
                raise ValueError(path)
            pixels = prepare_rgba(str(path), side, side, 7300 + index)
            outputs[side][index] = pixels
            pixels = pixels.astype(np.float32)
            pixels[:, :, :3] *= pixels[:, :, 3:] / 255
        else:
            name, row, x, y, _ = items[index]
            pixels = array(name)[row, y : y + side, x : x + side]
        for s in (side // 2, side // 4):
            pixels = cv2.resize(pixels, (s, s), interpolation=cv2.INTER_LINEAR)
            if rgba:
                straight = pixels.copy()
                straight[:, :, :3] *= 255 / np.maximum(pixels[:, :, 3:], 1e-4)
                outputs[s][index] = straight.round().clip(0, 255).astype(np.uint8)
            else:
                outputs[s][index] = pixels

    with ThreadPoolExecutor(12) as workers:
        list(workers.map(convert, range(len(items))))
    for s, p in files.items():
        outputs[s].flush()
        p.with_suffix(".partial").replace(p)
    print(label, root, len(items), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=["rgb", "rgba", "all"], default="all")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    index = select()
    if args.subset != "rgba":
        for side in COUNTS:
            prepare(side, index[str(side)])
    if args.subset != "rgb":
        prepare(512, index["validation"], TRANSPARENT)
        prepare(512, index["rgba"])


if __name__ == "__main__":
    main()
