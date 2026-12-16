"""Project training supply onto concrete widths with and without measured DDP rates."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from stdev.pipelines.ayvae.scaling import PROJECTION_SIZES, SIZES

sys.path.insert(0, str(Path(__file__).parent))
from fit import OUT, parameter_count, predict, read_curves, single_rate


def main() -> None:
    fit = json.loads((OUT / "fit.json").read_text())
    settings = fit["settings"]
    rows = read_curves(OUT / "curves.csv")
    projections = []
    for index, (width, depth, source, condition) in enumerate(SIZES + PROJECTION_SIZES):
        size = parameter_count(index) / 1e6
        single = single_rate(rows, size)
        trainers = np.arange(1, 8)
        estimate = single * settings["efficiency"] * trainers
        limits = (8 - trainers) * settings["encoder_rate"] * 4
        projected = np.minimum(estimate, limits)
        split = int(np.argmax(projected)) + 1
        rate = projected.max()
        measured = False
        probes = [p for p in fit["probes"] if p["index"] == index]
        if probes:
            measured = True
            best = 0.0
            for probe in probes:
                ranks = probe["ranks"]
                aggregate = probe["rate"]
                if min(aggregate, limits[ranks - 1]) > best:
                    best = min(aggregate, limits[ranks - 1])
                    split = ranks
            rate = best
        tokens = rate * 172800 / 1e9
        record = dict(
            index=index,
            million=size,
            width=width,
            depth=depth,
            source=source,
            condition=condition,
            measured=measured,
            trainers=split,
            billion=tokens,
            single=single,
            efficiency=rate / (single * split),
        )
        for name, scenario in fit["scenarios"].items():
            record[name] = predict(scenario["parameters"], size, tokens)
        projections.append(record)
    projections.sort(key=lambda row: row["million"])
    for row in projections:
        print(
            row["index"],
            row["million"],
            row["trainers"],
            round(row["billion"], 1),
            round(row["main"], 6),
            round(row["efficiency"], 4),
            "measured" if row["measured"] else "",
        )
    with (OUT / "candidates.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=list(projections[0]))
        writer.writeheader()
        writer.writerows(projections)


if __name__ == "__main__":
    main()
