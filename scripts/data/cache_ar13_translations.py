"""Freeze an exact translator and a noise seed into a reusable input pool for the universal student."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from inputs import ALL, ANCHORS, TRAIN, filename
from routes import FrozenAy, Translation, checkpoint, initial_translator


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def freeze(
    network: Translation,
    ay: FrozenAy,
    original: Path,
    destination: Path,
    seed: int,
    sha: str,
    limit: int,
) -> None:
    """Use fresh RGB noise and true boundary opacity in the same ordered latent layout as native Ay."""
    if original.parent not in (TRAIN, TRAIN / "photos") or destination.parent != original.parent:
        raise ValueError("Training cache only")
    means = np.load(original, mmap_mode="r")[:limit]
    side = int(original.stem.rsplit("_", 1)[-1]) // 8
    batch = 8 if side >= 48 else 16
    metadata = dict(
        source=original.name,
        translator=sha,
        seed=seed,
        batch=batch,
        count=len(means),
        inputs=hashlib.sha256(means).hexdigest(),
    )
    if destination.exists():
        previous = json.loads(destination.with_suffix(".json").read_text())
        if any(previous[k] != value for k, value in metadata.items()):
            raise FileExistsError(destination)
        return
    pending = destination.with_suffix(".pending")
    output = np.lib.format.open_memmap(pending, "w+", np.float16, (len(means), 48, side, side))
    rng = torch.Generator(device="cuda").manual_seed(seed)
    start = time.monotonic()
    for k in range(0, len(means), batch):
        codes = torch.tensor(means[k : k + batch], device="cuda", dtype=torch.float32)
        noise = torch.randn(
            len(codes), 48 if network.rgba else 32, side, side, device="cuda", generator=rng
        )
        noise[:, 32:] = 0
        with torch.autocast("cuda", torch.bfloat16):
            result = ay.complete(network(codes, noise))
        values = result.half().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError((original, k))
        output[k : k + batch] = values
    output.flush()
    metadata.update(seconds=time.monotonic() - start)
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    pending.replace(destination)
    print(destination.name, metadata, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--routes", nargs="+", required=True, help="Source:calls[:run[:ema or raw]]"
    )
    parser.add_argument("--prefix", required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["clean", "cycled", "alpha", "alpha4", "quarter", "drift", "relay"],
        default=["clean", "alpha", "quarter"],
    )
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--photos", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--sides", nargs="+", type=int, default=[1024, 768, 512])
    parser.add_argument("--seed", type=int, default=31317)
    args = parser.parse_args()
    ay = FrozenAy()
    for route in args.routes:
        key, calls, *extra = route.split(":")
        if key not in ALL[:-1]:
            raise ValueError(key)
        source = (
            initial_translator(key, int(calls))
            if not extra
            else checkpoint(int(extra[0]), "translator", extra[1] if len(extra) > 1 else "ema")
        )
        sha = digest(source)
        model = Translation(source)
        if model.calls != int(calls):
            raise ValueError(source)
        for mode in args.modes:
            transparent = mode in ("alpha", "alpha4")
            if transparent and not model.rgba:
                continue
            if mode == "quarter" and key not in ANCHORS and not args.extended:
                continue
            if args.photos:
                if mode in ("clean", "quarter"):
                    folder = TRAIN / "photos"
                    size = 512 if mode == "clean" else 256
                    freeze(
                        model,
                        ay,
                        filename(folder, key, size),
                        filename(folder, f"{args.prefix}_{key}", size),
                        args.seed + size,
                        sha,
                        args.limit,
                    )
                continue
            for side in [512] if transparent else args.sides:
                label = "rgba" if transparent else str(side)
                size = side // (4 if mode in ("quarter", "alpha4") else 2)
                limit = args.limit if side == 1024 else args.limit // 2
                prefix = mode + "_" if mode in ("cycled", "relay", "drift") else ""
                original = filename(TRAIN, f"{prefix}{key}_{label}", size)
                destination = filename(TRAIN, f"{args.prefix}_{prefix}{key}_{label}", size)
                freeze(model, ay, original, destination, args.seed + size, sha, limit)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
