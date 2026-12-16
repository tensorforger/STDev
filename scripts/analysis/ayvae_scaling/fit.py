"""Model/data power-law fit and independent fixed-time optima for AyVAE scaling."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.cache import read_rows
from stdev.pipelines.ayvae.scaling import DATA, ROOT, AyUpscaler, config

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_scaling"


@dataclass(frozen=True)
class Point:
    index: int
    million: float
    seconds: float
    billion: float
    loss: float
    rgb: float
    alpha: float


def parameter_count(index: int) -> int:
    with torch.device("meta"):
        return sum(p.numel() for p in AyUpscaler(config(index)).parameters())


def errors(path: Path, weights: np.ndarray) -> tuple[float, float, float]:
    scores = np.load(path)
    assert scores.shape == (len(weights), 2) and np.isfinite(scores).all()
    rgb, alpha = np.average(scores, weights=weights, axis=0)
    return (float((2 * rgb + alpha) / 3), float(rgb), float(alpha))


def read_curves(path: Path) -> list[Point]:
    """Refit the archived measurements without the original cache or weights."""
    with path.open() as file:
        return [
            Point(
                int(row["index"]),
                float(row["million"]),
                int(row["seconds"]),
                float(row["billion"]),
                float(row["loss"]),
                float(row["rgb"]),
                float(row["alpha"]),
            )
            for row in csv.DictReader(file)
        ]


def points() -> list[Point]:
    weights = np.array([row.tokens for row in read_rows(DATA / "validation.jsonl")])
    result = []
    for index in range(8):
        params = parameter_count(index)
        root = ROOT / str(index)
        history = [json.loads(line) for line in (root / "curve.jsonl").read_text().splitlines()]
        snapshots = {row["snapshot"]: row for row in history if "snapshot" in row}
        for time, row in sorted(snapshots.items()):
            result.append(
                Point(
                    index,
                    params / 1e6,
                    time,
                    row["tokens"] / 1e9,
                    *errors(root / f"val_{time}.npy", weights),
                )
            )
    return result


def predict(
    coefficients: np.ndarray,
    size: np.ndarray,
    tokens: np.ndarray,
    fraction: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Power law in millions of active parameters and billions of target token presentations."""
    floor, a, b, alpha, beta, gain = coefficients
    decay = np.exp(-gain * np.maximum(0.0, 2 * fraction - 1))
    return floor + a * (size / 10) ** (-alpha) + b * tokens ** (-beta) * decay


def fit(rows: list[Point], metric: str = "loss", decay: bool = True) -> tuple[np.ndarray, float]:
    size = np.array([r.million for r in rows])
    tokens = np.array([r.billion for r in rows])
    fraction = np.array([r.seconds for r in rows]) / 3600
    target = np.array([getattr(r, metric) for r in rows])

    def residual(parameters: np.ndarray) -> np.ndarray:
        return np.log(predict(parameters, size, tokens, fraction)) - np.log(target)

    results = []
    for exponent in (0.1, 0.4, 0.8):
        guess = [0.8 * min(target), 0.04, 0.06, exponent, exponent, 0.0]
        results.append(
            least_squares(
                residual,
                guess,
                bounds=(
                    [0.0, 0.0, 0.0, 0.01, 0.01, 0.0],
                    [min(target), 5.0, 5.0, 2.0, 2.0, 2.0 if decay else 1e-12],
                ),
                loss="soft_l1",
                f_scale=0.01,
                max_nfev=3000,
            )
        )
    best = min(results, key=lambda r: r.cost)
    return best.x, float(np.sqrt(np.mean(best.fun**2)))


def frontier(rows: list[Point]) -> list[dict]:
    """Local parabolas around interior minima in log parameter count, at equal elapsed time."""
    output = []
    for time in sorted({r.seconds for r in rows}):
        current = sorted((r for r in rows if r.seconds == time), key=lambda r: r.million)
        best = int(np.argmin([r.loss for r in current]))
        winner = current[best]
        optimum = None
        if 0 < best < len(current) - 1:
            selected = current[best - 1 : best + 2]
            a, b, _ = np.polyfit(
                np.log([r.million for r in selected]), [r.loss for r in selected], 2
            )
            optimum = float(np.exp(-b / (2 * a))) if a > 0 else None
        output.append(
            dict(seconds=time, winner=winner.million, loss=winner.loss, interpolated=optimum)
        )
    return output


def single_rate(rows: list[Point], size: np.ndarray | float) -> np.ndarray | float:
    """Interpolate single-GPU rates and use inverse size beyond the largest trial."""
    ends = sorted((r for r in rows if r.seconds == 3600), key=lambda r: r.million)
    sizes = np.array([r.million for r in ends])
    rates = np.array([r.billion * 1e9 / r.seconds for r in ends])
    interpolated = np.exp(np.interp(np.log(size), np.log(sizes), np.log(rates)))
    return interpolated * np.minimum(1.0, sizes[-1] / size)


def probe_rate(rows: list[Point], path: Path) -> dict:
    """Measure the correction for synchronous training relative to the single-GPU curve."""
    first, second = json.loads(path.read_text())
    index = first["index"]
    ranks = first["ranks"]
    if (
        (first["accumulation"], second["accumulation"]) != (1, 2)
        or index != second["index"]
        or ranks != second["ranks"]
        or not 1 <= ranks <= 7
    ):
        raise ValueError(f"Incompatible throughput measurements in {path}")
    size = parameter_count(index) / 1e6
    rate = 0.4 * first["global_tokens_s"] + 0.6 * second["global_tokens_s"]
    factor = rate / (ranks * single_rate(rows, size))
    return dict(index=index, ranks=ranks, million=size, rate=rate, factor=factor)


def estimate(
    rows: list[Point], coefficients: np.ndarray, encoder_rate: float, efficiency: float
) -> dict:
    """Search measured hardware rates and a conservative inverse-size tail."""
    grid = np.geomspace(min(r.million for r in rows), 800.0, 1500)
    trainer_rate = single_rate(rows, grid) * efficiency
    splits = np.arange(1, 8)
    capacity = np.minimum(
        trainer_rate[:, None] * splits[None, :], encoder_rate * 4 * (8 - splits[None, :])
    )
    selected = np.argmax(capacity, axis=1)
    tokens = capacity.max(1) * 48 * 3600 / 1e9
    losses = predict(coefficients, grid, tokens)
    k = int(np.argmin(losses))
    near = grid[losses <= losses[k] * 1.005]
    return dict(
        million=float(grid[k]),
        billion=float(tokens[k]),
        trainers=int(splits[selected[k]]),
        loss=float(losses[k]),
        near=[float(near.min()), float(near.max())],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder-rate", type=float, required=True)
    rates = parser.add_mutually_exclusive_group(required=True)
    rates.add_argument("--efficiency", type=float)
    rates.add_argument("--probes", type=Path, nargs="+", help="Measured DDP timing files.")
    parser.add_argument("--curves", type=Path, help="Use archived validation curves.")
    args = parser.parse_args()
    rows = read_curves(args.curves) if args.curves else points()
    probes = [probe_rate(rows, path) for path in args.probes or []]
    if probes:
        args.efficiency = float(np.exp(np.log([p["factor"] for p in probes]).mean()))
        print("rate calibration", probes, args.efficiency)
    settings = dict(encoder_rate=args.encoder_rate, efficiency=args.efficiency)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "curves.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(map(asdict, rows))
    profile = frontier(rows)
    print("frontier", profile)
    scenarios = {}
    choices = [
        ("main", 450, 3600, "loss", True),
        ("late", 900, 3600, "loss", True),
        ("constant", 450, 1800, "loss", False),
        ("no_schedule", 450, 3600, "loss", False),
        ("rgb", 450, 3600, "rgb", True),
        ("alpha", 450, 3600, "alpha", True),
        ("late_only", 1800, 3600, "loss", False),
    ]
    for name, start, end, metric, decay in choices:
        selected = [r for r in rows if start <= r.seconds <= end]
        parameters, error = fit(selected, metric, decay)
        result = estimate(rows, parameters, args.encoder_rate, args.efficiency)
        scenarios[name] = dict(parameters=parameters.tolist(), log_rmse=error, **result)
        print(name, parameters.round(5), round(error, 5), result, flush=True)
    for omitted in range(8):
        parameters, error = fit([r for r in rows if r.seconds >= 450 and r.index != omitted])
        scenarios[f"omit_{omitted}"] = dict(
            parameters=parameters.tolist(),
            log_rmse=error,
            **estimate(rows, parameters, args.encoder_rate, args.efficiency),
        )
    print("leave-one-size-out", [round(scenarios[f"omit_{i}"]["million"], 1) for i in range(8)])
    (OUT / "fit.json").write_text(
        json.dumps(
            dict(settings=settings, probes=probes, frontier=profile, scenarios=scenarios), indent=2
        )
    )


if __name__ == "__main__":
    main()
