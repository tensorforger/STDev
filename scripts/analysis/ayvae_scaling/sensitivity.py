"""Paired validation resampling and alternative hardware budgets for the sizing projection."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from stdev.pipelines.ayvae.cache import read_rows
from stdev.pipelines.ayvae.scaling import DATA, ROOT

sys.path.insert(0, str(Path(__file__).parent))
from fit import OUT, estimate, fit, points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    rows = points()
    selected = [row for row in rows if row.seconds >= 450]
    validation = read_rows(DATA / "validation.jsonl")
    weights = np.array([r.tokens for r in validation])
    scores = np.stack(
        [
            np.load(ROOT / str(r.index) / f"val_{int(r.seconds)}.npy") @ np.array([2.0, 1.0]) / 3
            for r in selected
        ]
    )
    settings = json.loads((OUT / "fit.json").read_text())["settings"]
    rng = np.random.default_rng(130)
    results = []
    for _ in range(args.samples):
        indices = rng.integers(len(weights), size=len(weights))
        losses = np.average(scores[:, indices], weights=weights[indices], axis=1)
        sample = [
            replace(row, loss=float(value)) for row, value in zip(selected, losses, strict=True)
        ]
        parameters, error = fit(sample)
        results.append(
            dict(
                log_rmse=error,
                parameters=parameters.tolist(),
                **estimate(rows, parameters, **settings),
            )
        )
    parameters, _ = fit(selected)
    hardware = []
    for efficiency in [0.5, 0.65, 0.8, 0.95, 1.0]:
        for encoder_rate in [150000, 225000, 300000, 375000]:
            hardware.append(
                dict(
                    efficiency=efficiency,
                    encoder_rate=encoder_rate,
                    **estimate(rows, parameters, encoder_rate, efficiency),
                )
            )
    for items in [results, hardware]:
        print(np.quantile([item["million"] for item in items], [0.0, 0.025, 0.5, 0.975, 1.0]))
    (OUT / "sensitivity.json").write_text(
        json.dumps(dict(resamples=results, hardware=hardware), indent=2)
    )


if __name__ == "__main__":
    main()
