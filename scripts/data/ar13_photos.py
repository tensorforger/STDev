"""Recreate half- and quarter-scale supervision for the original screened AR12 photo mixture."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.vae.producer import thumbnail

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from data_v1 import read
from encode_ar13 import ALL, AXIS, HOLDOUT, Native, cache, filename
from inputs import TRAIN

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from photos import RGB, TAIGA

FOLDER = TRAIN / "photos"
AUDIT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive/photo_overlap.json"


def prepare() -> None:
    """Keep AR12's approved indices in their original order, checking each against both test sets."""
    rows = json.loads((TAIGA / "index.json").read_text())
    if len(rows) != 19957 or len({tuple(item) for item in rows}) != len(rows):
        raise ValueError("The original photo indices must be complete and unique")
    paths = [filename(FOLDER, "rgb", side) for side in (512, 256)]
    if AUDIT.exists() and all(p.exists() for p in paths):
        return
    refs = [read(folder / "rgb.npy") for folder in (AXIS, HOLDOUT)]
    reserved = {hashlib.sha256(image).digest() for array in refs for image in array}
    small = np.stack([thumbnail(x) for array in refs for x in array])
    corpus = np.concatenate([small, small[:, :, ::-1]]).reshape(4000, -1)
    half, quarter = [
        np.lib.format.open_memmap(
            path.with_suffix(".partial"), "w+", np.uint8, (len(rows), side, side, 3)
        )
        for path, side in zip(paths, (512, 256), strict=True)
    ]

    def convert(index: int) -> np.ndarray:
        """Resize one screened source and return its normalized luminance thumbnail."""
        shard, row = rows[index]
        image = read(RGB / f"{shard:03d}.npy")[row]
        if image.shape != (1024, 1024, 3) or hashlib.sha256(image).digest() in reserved:
            raise ValueError((index, "Invalid training input or exact match"))
        half[index] = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
        quarter[index] = cv2.resize(half[index], (256, 256), interpolation=cv2.INTER_LINEAR)
        return thumbnail(image)

    with ThreadPoolExecutor(10) as pool:
        thumbnails = np.stack(list(pool.map(convert, range(len(rows))))).reshape(len(rows), -1)
    scores = (thumbnails @ corpus.T).reshape(len(rows), 2, 2, 1000).max(1)
    suspicious = np.argwhere(scores >= 0.95)
    summary = dict(
        count=len(rows),
        index_sha256=hashlib.sha256((TAIGA / "index.json").read_bytes()).hexdigest(),
        maxima=scores.max(axis=(0, 2)).tolist(),
        high=[(i, s, j, float(scores[i, s, j])) for i, s, j in suspicious.tolist()],
        exact_matches=0,
    )
    for array, path in zip((half, quarter), paths, strict=True):
        array.flush()
        path.with_suffix(".partial").replace(path)
    AUDIT.write_text(json.dumps(summary, indent=2) + "\n")
    print(AUDIT, summary["maxima"], len(suspicious), flush=True)


def full_frames(source: str) -> None:
    """Index the existing full-frame H3 and FLUX.2 means by the same approved row order."""
    path = filename(FOLDER, source, 1024)
    if path.exists():
        return
    prefix = {"h3image": "h3", "flux2": "flux"}[source]
    rows = json.loads((TAIGA / "index.json").read_text())
    if (
        hashlib.sha256((TAIGA / "index.json").read_bytes()).hexdigest()
        != json.loads(AUDIT.read_text())["index_sha256"]
    ):
        raise ValueError("The screened index changed")
    data = read(TAIGA / f"{prefix}_000.npy")
    output = np.lib.format.open_memmap(
        path.with_suffix(".partial"), "w+", np.float16, (len(rows), *data.shape[1:])
    )
    for index, (shard, item) in enumerate(rows):
        output[index] = read(TAIGA / f"{prefix}_{shard:03d}.npy")[item]
    output.flush()
    path.with_suffix(".partial").replace(path)
    print(source, len(rows), output.shape, flush=True)


def partition(name: str, codec: Native | None, size: int, part: int, total: int) -> None:
    """Distribute contiguous full batches across cards and restore exact input order when joining."""
    path = filename(FOLDER, name, size)
    if path.exists():
        return
    source = filename(FOLDER, "rgb", size)
    targets = read(source)
    if not (1 < total <= 16 and len(targets) == 19957 and -1 <= part < total):
        raise ValueError((total, part))
    batch = 4 if name == "h3image" else 8
    offsets = [len(targets) // (batch * total) * i * batch for i in range(total)] + [len(targets)]
    pieces = [path.with_stem(f"{path.stem}_part{i}of{total}") for i in range(total)]
    if part != -1:
        if codec is None:
            raise ValueError(name)
        if not pieces[part].exists():
            window = targets[offsets[part] : offsets[part + 1]]
            temporary = pieces[part].with_stem("input_" + pieces[part].stem)
            with temporary.open("xb") as handle:
                np.save(handle, window)
            try:
                cache(codec, temporary, pieces[part], batch)
            finally:
                temporary.unlink()
        return
    rows = [read(piece) for piece in pieces]
    output = np.lib.format.open_memmap(
        path.with_suffix(".partial"), "w+", np.float16, (len(targets), *rows[0].shape[1:])
    )
    metadata = []
    for i, (piece, values) in enumerate(zip(pieces, rows, strict=True)):
        section = slice(offsets[i], offsets[i + 1])
        entry = json.loads(piece.with_suffix(".json").read_text())
        if entry["sha256"] != hashlib.sha256(targets[section]).hexdigest() or len(values) != len(
            targets[section]
        ):
            raise ValueError(f"Ordering mismatch in {piece}")
        metadata.append(entry)
        output[section] = values
    output.flush()
    summary = dict(
        source=source.name,
        sha256=hashlib.sha256(targets).hexdigest(),
        outputs=list(output.shape),
        dtype=str(output.dtype),
        partitions=metadata,
    )
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    path.with_suffix(".partial").replace(path)
    for piece in pieces:
        piece.unlink()
        piece.with_suffix(".json").unlink()
    print(path, output.shape, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--full", nargs="+", choices=("h3image", "flux2"))
    parser.add_argument("--sources", nargs="+", choices=ALL)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--part", type=int, default=-1, help="Zero-based partition, omit to join")
    parser.add_argument("--sides", nargs="+", type=int, choices=(512, 256), default=(512, 256))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    FOLDER.mkdir(exist_ok=True, parents=True)
    if args.prepare:
        prepare()
    for name in args.full or ():
        full_frames(name)
    for name in args.sources or ():
        if args.parts > 1 and args.part == -1:
            for side in args.sides:
                partition(name, None, side, args.part, args.parts)
            continue
        codec = Native(name, training_cache=True)
        for side in args.sides:
            if args.parts > 1:
                partition(name, codec, side, args.part, args.parts)
                continue
            cache(
                codec,
                filename(FOLDER, "rgb", side),
                filename(FOLDER, name, side),
                4 if name == "h3image" else 8 if side == 512 else 12,
            )
        del codec
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
