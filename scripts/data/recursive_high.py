"""Extend the screened photo cache to 1024² standalone translation for additional native spaces."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ar13_photos import ALL, AUDIT, FOLDER, RGB, TAIGA, TRAIN, Native, filename, read

CACHE = TRAIN / "full_photos"


def approved() -> list[list[int]]:
    """Use the same audited row order as the 512² and 256² training means."""
    report = json.loads(AUDIT.read_text())
    data = (TAIGA / "index.json").read_bytes()
    rows = json.loads(data)
    if (
        report["count"] != len(rows)
        or report["exact_matches"] != 0
        or hashlib.sha256(data).hexdigest() != report["index_sha256"]
    ):
        raise ValueError(AUDIT)
    return rows


def batch_of(rows: list[list[int]], start: int, count: int, half: np.ndarray) -> np.ndarray:
    """Return byte NHWC RGB and verify each corresponding low frame before encoding."""
    buffer = np.empty((count, 1024, 1024, 3), dtype=np.uint8)
    for offset in range(count):
        shard, index = rows[start + offset]
        frame = read(RGB / f"{shard:03d}.npy")[index]
        if frame.shape != (1024, 1024, 3) or frame.dtype != np.uint8:
            raise ValueError((shard, index))
        if not np.array_equal(
            cv2.resize(frame, (512, 512), interpolation=cv2.INTER_LINEAR), half[start + offset]
        ):
            raise ValueError((start, offset, "Unaligned full and half images"))
        buffer[offset] = frame
    return buffer


@torch.inference_mode()
def encode(source: str, rows: list[list[int]], batch: int, smoke: bool) -> None:
    path = filename(CACHE, source, 1024)
    destination = filename(FOLDER, source, 1024)
    info = dict(
        index=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        count=len(rows),
        source=source,
        batch=batch,
    )
    if not smoke and destination.exists() and (not path.exists() or not destination.samefile(path)):
        raise FileExistsError(destination)
    if not smoke and path.exists():
        stored = json.loads(path.with_suffix(".json").read_text())
        if (
            any(stored[k] != v for k, v in info.items())
            or hashlib.sha256(read(path)).hexdigest() != stored["outputs_sha256"]
        ):
            raise FileExistsError(path)
    else:
        half = read(filename(FOLDER, "rgb", 512))
        encoder = Native(source, training_cache=True)
        pending = path.with_suffix(".pending")
        digest = hashlib.sha256()
        begin = time.monotonic()
        for i in range(0, len(rows), batch):
            inputs = batch_of(rows, i, min(len(rows) - i, batch), half)
            digest.update(inputs)
            images = torch.from_numpy(inputs).cuda().permute(0, 3, 1, 2).float() / 255
            values = encoder.encode(images).half().cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError((source, i))
            if not i:
                shape = (len(rows), *values.shape[1:])
                array = (
                    np.empty(shape, np.float16)
                    if smoke
                    else np.lib.format.open_memmap(pending, "w+", np.float16, shape)
                )
            array[i : i + len(values)] = values
        info.update(
            seconds=time.monotonic() - begin,
            input_sha256=digest.hexdigest(),
            outputs_sha256=hashlib.sha256(array).hexdigest(),
            outputs=array.shape,
        )
        print(info, flush=True)
        if smoke:
            return
        array.flush()
        path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        pending.replace(path)
    if not destination.exists():
        destination.symlink_to(
            path.resolve().relative_to(destination.parent.resolve(), walk_up=True)
        )
    if not path.samefile(destination):
        raise ValueError(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        choices=[s for s in ALL if s not in ("ay", "h3image", "flux2")],
    )
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--limit", type=int, default=6144)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True)
    rows = approved()
    if args.batch < 1 or not 1 <= args.limit <= len(rows):
        raise ValueError(args)
    for name in args.sources:
        encode(name, rows[: 8 if args.smoke else args.limit], args.batch, args.smoke)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
