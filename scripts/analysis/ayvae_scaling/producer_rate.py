"""Measure end-to-end steady encoder capacity from the four source timings."""

import argparse
from collections import defaultdict
from pathlib import Path

from stdev.pipelines.ayvae.cache import SOURCES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    totals = defaultdict(lambda: [0.0, 0.0, 0.0])
    for log in args.logs:
        for line in log.read_text().splitlines():
            if line.startswith("done "):
                _, name, images, tokens, seconds = line.split()
                totals[name][0] += int(images)
                totals[name][1] += int(tokens)
                totals[name][2] += float(seconds)
    tokens_per_group = 0.0
    seconds_per_group = 0.0
    for name in SOURCES:
        images, tokens, seconds = totals[name]
        print(
            name,
            int(images),
            int(tokens),
            round(seconds, 2),
            round(images / seconds, 2),
            round(tokens / seconds),
        )
        tokens_per_group += tokens / images
        seconds_per_group += seconds / images
    print(
        "equal mix", round(tokens_per_group / seconds_per_group), len(SOURCES) / seconds_per_group
    )


if __name__ == "__main__":
    main()
