"""Audit the source, order and exact model revision of frozen translation pools before reuse."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    RESEARCH_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
)

TRAIN = TRAINING_DATA_DIRECTORY / "recursive_mix"
RUNS = RESEARCH_OUTPUTS_DIRECTORY / "ar13_recursive"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"


def check(path: Path, prefix: str, hashes: dict[str, dict]) -> dict:
    """Validate the cache metadata and shape and independently digest the ordered rows."""
    record = json.loads(path.with_suffix(".json").read_text())
    original = path.with_name(record["source"])
    if path.name != prefix + "_" + original.name:
        raise ValueError(path)
    key = record["translator"]
    if key not in hashes:
        raise ValueError((path, "Unidentified weights", key))
    model = hashes[key]
    words = original.stem.split("_")
    if words[0] in ("relay", "drift", "cycled"):
        words = words[1:]
    if words[0] != model["space"]:
        raise ValueError((path, model))
    values = np.load(path, mmap_mode="r")
    count = record["count"]
    inputs = np.load(original, mmap_mode="r")[:count]
    side = int(original.stem.rsplit("_", 1)[-1]) // 8
    if (
        values.shape != (count, 48, side, side)
        or values.dtype != np.float16
        or inputs.dtype != np.float16
    ):
        raise ValueError((path, values.shape))
    if len(inputs) != count or hashlib.sha256(inputs).hexdigest() != record["inputs"]:
        raise ValueError(f"Reordered source for {path}")
    if any(not np.isfinite(values[i : i + 64]).all() for i in range(0, count, 64)):
        raise ValueError(f"Nonfinite generated input {path}")
    return dict(
        path=str(path.relative_to(TRAIN)),
        **model,
        output_sha256=hashlib.sha256(values).hexdigest(),
        **record,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", nargs="+", type=int)
    source.add_argument("--stock", type=int, choices=(1, 4))
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    if not re.fullmatch("[a-z][a-z0-9_]+", args.prefix):
        raise ValueError(args.prefix)
    hashes = {}
    if args.stock:
        sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
        from inputs import ALL
        from routes import initial_translator

        for space in ALL[:-1]:
            with initial_translator(space, args.stock).open("rb") as stream:
                key = hashlib.file_digest(stream, "sha256").hexdigest()
            hashes[key] = dict(run=None, weights="stock", space=space, calls=args.stock)
    for number in args.runs or ():
        directory = RUNS / f"run_{number:04d}" / "checkpoints"
        for file in directory.glob("translator_*.safetensors"):
            with safe_open(file, framework="numpy") as weights:
                spec = json.loads(weights.metadata()["ar13"])
                plan = spec["plan"]
                if plan["number"] != number or spec["part"] != "translator":
                    raise ValueError(file)
            with file.open("rb") as stream:
                key = hashlib.file_digest(stream, "sha256").hexdigest()
            hashes[key] = dict(
                run=number, weights=spec["weights"], space=plan["source"], calls=plan["calls"]
            )
    records = []
    for folder in (TRAIN, TRAIN / "photos"):
        for name in sorted(folder.glob(args.prefix + "_*.npy")):
            records.append(check(name, args.prefix, hashes))
    rows = sum(r["count"] for r in records)
    if (
        not rows
        or (args.expected and args.expected != len(records))
        or {r["run"] for r in records} != set(args.runs or [None])
    ):
        raise ValueError((rows, len(records), args.expected))
    destination = OUTPUT / ("translations_" + args.prefix + ".json")
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists() and records != json.loads(destination.read_text()):
        raise ValueError("Pool changed since verification")
    destination.write_text(json.dumps(records, indent=2) + "\n")
    print(destination, len(records), "arrays", rows, "inputs")


if __name__ == "__main__":
    main()
