"""Make disjoint, equally mixed pools with a global training calibration and paired holdout."""

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter

from stdev.pipelines.ayvae.cache import SOURCES, Row, calibrate, read_rows, records, write_rows
from stdev.pipelines.ayvae.scaling import DATA


def summary(rows: list[Row]) -> dict:
    return dict(
        count=len(rows),
        sources=dict(Counter(r.name for r in rows)),
        shapes=len({(r.height, r.width) for r in rows}),
        tokens=sum(r.tokens for r in rows),
        mean_tokens=statistics.mean(r.tokens for r in rows),
        variants=dict(Counter(r.variant for r in rows)),
        hff=statistics.mean(r.hff for r in rows),
        pixels=[min(r.tokens for r in rows) * 64, max(r.tokens for r in rows) * 64],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("counts", nargs=8, type=int)
    options = parser.parse_args()
    groups = records()
    pilot = {row.digest for row in read_rows(DATA / "records_0.jsonl")}
    excluded = (
        pilot | {item[1] for item in json.loads((DATA / "duplicates.json").read_text())}
        if (DATA / "duplicates.json").exists()
        else pilot
    )
    groups = {
        key: [row for row in rows if row.digest not in excluded] for key, rows in groups.items()
    }
    sizes = [1024, 2048, 4096] + options.counts
    required = sum(sizes) // 4
    assert all(size % 4 == 0 for size in sizes)
    for name, group in groups.items():
        print(name, len(group), required)
        assert len(group) >= required
        group.sort(key=lambda r: hashlib.sha256(("mix728" + r.digest).encode()).digest())
    offset = 0
    output = {}
    allocated = set()
    for index, (name, count) in enumerate(
        zip(
            ["validation", "test", "calibration"] + [f"pool_{i}" for i in range(8)],
            sizes,
            strict=True,
        )
    ):
        rows = []
        for slot in range(offset, offset + count // 4):
            batch = [groups[key][slot] for key in SOURCES]
            random.Random(333 + slot).shuffle(batch)
            rows.extend(batch)
        offset += count // 4
        assert len({r.digest for r in rows} - allocated) == count
        allocated.update(r.digest for r in rows)
        output[name] = summary(rows)
        print(name, output[name], flush=True)
        write_rows(DATA / f"{name}.jsonl", rows)
        if name == "calibration":
            calibrate(rows, DATA / "stats.safetensors")
    (DATA / "split.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
