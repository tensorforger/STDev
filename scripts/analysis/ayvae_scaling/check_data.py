"""Verify stored pairs, raw codes and disjointness before the timed launch."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors import safe_open

from stdev.paths import DEV_DIRECTORY
from stdev.pipelines.ayvae.cache import SOURCES, Row, calibrate, read_rows, records, write_rows
from stdev.pipelines.ayvae.scaling import DATA


def validate(row: Row) -> str:
    """Reject invalid or nonfinite pairs and fingerprint the target means."""
    path = DATA / row.name / f"{row.digest}.safetensors"
    with safe_open(path, framework="pt", device="cpu") as file:
        assert file.get_tensor("hff").item() == row.hff and 0 <= row.hff <= 1
        for name, scale in [("source", 16), ("target", 8)]:
            tensor = file.get_tensor(name)
            channels = 48 if row.name == "prism" else 32
            assert tensor.shape == (1, channels, row.height // scale, row.width // scale), path
            raw = tensor.view(-1).view(torch.int16).numpy()
            assert not np.any((raw & 0x7F80) == 0x7F80), path
            if channels == 32:
                assert (
                    DATA
                    / "opaque"
                    / f"{row.height * 8 // scale}_{row.width * 8 // scale}.safetensors"
                ).exists()
        return hashlib.blake2b(raw, digest_size=16).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    if args.pilot:
        path = DATA / "records_0.jsonl"
        if not path.exists():
            groups = records()
            rows = [row for name in SOURCES for row in groups[name][:256]]
            assert len(rows) == 1024
            write_rows(path, rows)
        calibrate(read_rows(path), DEV_DIRECTORY / "test.safetensors")
        return
    owners = {}
    fingerprints = DATA / "verified.jsonl"
    verified = {}
    if fingerprints.exists():
        for line in fingerprints.read_text().splitlines():
            key, checksum = json.loads(line)
            verified[key] = checksum

    def checksum(row: Row) -> str:
        if row.digest in verified:
            return verified[row.digest]
        return validate(row)

    groups = records() if args.inventory else None
    duplicate = []
    names = ["validation", "test", "calibration"] + [f"pool_{i}" for i in range(8)]
    if groups:
        names = list(groups)
    with ThreadPoolExecutor(12) as pool, fingerprints.open("a") as log:
        for name in names:
            rows = groups[name] if groups else read_rows(DATA / f"{name}.jsonl")
            for row, digest in zip(rows, pool.map(checksum, rows), strict=True):
                if row.digest not in verified:
                    log.write(json.dumps([row.digest, digest]) + "\n")
                if digest in owners:
                    duplicate.append((name, row.digest, owners[digest]))
                else:
                    owners[digest] = (name, row.digest)
            print(name, len(rows), len(duplicate), flush=True)
    print("Distinct targets", len(owners))
    if args.inventory:
        (DATA / "duplicates.json").write_text(json.dumps(duplicate))
        return
    if duplicate:
        raise ValueError(f"{len(duplicate)} duplicate targets")


if __name__ == "__main__":
    main()
