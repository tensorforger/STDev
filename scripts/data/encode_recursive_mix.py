"""Cache native means for the training crops and separate RGBA test set."""

import argparse
import json
import sys

import numpy as np
import torch

from stdev.paths import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/data"))
from encode_ar13 import ALL, ANCHORS, Native, cache, filename
from inputs import TRAIN
from recursive_mix import TRANSPARENT, array


def materialize() -> None:
    """Only duplicate the full-resolution subset used for one-to-one translation."""
    for side, limit in ((512, 4096), (768, 2048), (1024, 2048)):
        dest = filename(TRAIN, str(side), side)
        if dest.exists():
            continue
        rows = json.loads((TRAIN / f"{side}.json").read_text())[:limit]
        values = np.lib.format.open_memmap(
            dest.with_suffix(".partial"), "w+", np.uint8, (len(rows), side, side, 3)
        )
        for index, (name, row, x, y, _) in enumerate(rows):
            values[index] = array(name)[row, y : y + side, x : x + side]
        values.flush()
        dest.with_suffix(".partial").replace(dest)
        print(dest, limit, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--sources", nargs="+", choices=ALL)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["low", "high", "alpha", "quarter"],
        default=["low", "quarter", "alpha"],
    )
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    if args.materialize:
        materialize()
    for name in args.sources or ():
        codec = Native(name, training_cache=True)
        for mode in args.modes:
            if mode == "alpha":
                if name in ("qwen", "ming", "ay"):
                    for folder in (TRANSPARENT, TRAIN):
                        for size in (512, 256):
                            cache(
                                codec,
                                filename(folder, "rgba", size),
                                filename(folder, name + "_rgba", size),
                                args.batch or 6,
                            )
                continue
            if mode == "quarter" and name not in ANCHORS:
                continue
            for side in (1024, 768, 512):
                size = side // {"low": 2, "high": 1, "quarter": 4}[mode]
                batch = 2 if size > 768 else 4 if size > 512 else 8 if size > 256 else 12
                if name == "h3image":
                    batch = min(batch, 2 if size >= 768 else 4)
                cache(
                    codec,
                    filename(TRAIN, str(side), size),
                    filename(TRAIN, f"{name}_{side}", size),
                    args.batch or batch,
                )
        del codec
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
