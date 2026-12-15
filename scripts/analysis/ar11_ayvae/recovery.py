"""Estimate paired calibration differences for width-matched depth pruning."""

import argparse
import json

import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="*", default=["minute_05", "minute_15", "model"])
    arguments = parser.parse_args()
    base = ANALYSIS_OUTPUTS_DIRECTORY / "ar11_ayvae" / "velocity"
    for checkpoint in arguments.checkpoints:
        for first in (4, 6):
            names = [f"run_{value:04d}" for value in (first, first + 1)]
            runs = [
                json.loads((base / name / f"{checkpoint}_32_16_112.json").read_text())
                for name in names
            ]
            assert runs[0]["layers"] == runs[1]["layers"] and runs[0]["sigmas"] == runs[1]["sigmas"]
            errors = np.array([data["mse"]["full"] for data in runs]).mean(axis=2)
            differences = errors[1] - errors[0]
            generator = np.random.default_rng(116)
            resamples = generator.choice(differences, size=(10000, len(differences)), replace=True)
            interval = np.quantile(resamples.mean(axis=1), [0.025, 0.975])
            print(
                checkpoint,
                names,
                errors.mean(1).round(5),
                round(differences.mean(), 5),
                interval.round(5),
            )


if __name__ == "__main__":
    main()
