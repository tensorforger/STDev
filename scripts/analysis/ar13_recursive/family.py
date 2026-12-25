"""Compare one shared upscaler per size and one translator per source and call count."""

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel import AXIS, HOLDOUT, Chain, measurements, spelling


@dataclass(frozen=True)
class Pair:
    """Scale ratios and deltas from a constant set of sources, at the same seed as stock."""

    one: float
    two: float
    four: float
    psnr: float
    lpips: float

    @property
    def cost(self) -> float:
        return math.sqrt(self.two * self.four)


def combine(rows: list[Pair]) -> Pair:
    """Geometric mean of ratios, arithmetic mean of differences."""
    return Pair(
        *(statistics.geometric_mean(getattr(r, k) for r in rows) for k in ("one", "two", "four")),
        *(statistics.mean(getattr(r, k) for r in rows) for k in ("psnr", "lpips")),
    )


def measure(chain: Chain, seed: int, data: dict, missing: dict) -> Pair | None:
    ratios = []
    metrics = []
    for factor in (1, 2, 4):
        keys = [chain.endpoint(factor, "", seed, flag) for flag in (True, False)]
        if not all(key in data for key in keys):
            for control, key in zip((True, False), keys, strict=True):
                if key not in data:
                    missing[key] = control
            continue
        stock, trial = [data[k] for k in keys]
        ratios.append(trial["patch_fid"] / stock["patch_fid"])
        if factor > 1:
            metrics.append([trial[k] - stock[k] for k in ("psnr", "alex_lpips")])
    if len(ratios) != 3:
        return None
    return Pair(*ratios, *(statistics.mean(items) for items in zip(*metrics, strict=True)))


def cells(row: Pair) -> str:
    """Ratio columns followed by absolute fidelity changes."""
    return (
        " ".join(f"{100 * (v - 1):+7.2f}%" for v in (row.cost, row.two, row.four, row.one))
        + f" {row.psnr:+6.3f} {row.lpips:+8.5f}"
    )


def options(path: Path) -> dict:
    """A grid has model keys like flux2_1 and ay_100 and one list of EMA run numbers per key."""
    specs = json.loads(path.read_text())
    if not (
        any(k.startswith("ay_") for k in specs) and any(not k.startswith("ay_") for k in specs)
    ):
        raise ValueError("Include a shared upscaler and at least one translated source")
    grid = {}
    for name, values in specs.items():
        if not isinstance(values, list) or not values or len(values) != len(set(values)):
            raise ValueError(name)
        if not all(i is None or isinstance(i, int) and i >= 0 for i in values):
            raise ValueError("Use an integer run number or null for the official weights")
        grid[name] = values
    return grid


def compare(args: argparse.Namespace) -> None:
    choices = options(args.grid)
    data = {
        spelling(**r["route"]): r
        for r in measurements(HOLDOUT if args.holdout else AXIS, args.count)
    }
    teachers = {k: v for k, v in choices.items() if not k.startswith("ay_")}
    sizes = {int(k[3:]): v for k, v in choices.items() if k.startswith("ay_")}
    missing = {}
    costs = {}
    for name, models in teachers.items():
        source, calls = name.rsplit("_", 1)
        for size, upscalers in sizes.items():
            for t, u in product(models, upscalers):
                chain = Chain(source, int(calls), size, t, u)
                rows = [measure(chain, seed, data, missing) for seed in args.seeds]
                if all(rows):
                    costs[name, t, size, u] = combine(rows)
    if args.missing:
        for key, stock in missing.items():
            if args.missing == "all" or stock == (args.missing == "stock"):
                print(key)
        return
    if missing:
        raise ValueError(f"{len(missing)} missing measurements. Run with --missing all")
    summaries = []
    for group in product(*sizes.values()):
        selected = dict(zip(sizes, group, strict=True))
        decision = {f"ay_{k}": v for k, v in selected.items()}
        outcomes = {}
        for name, models in teachers.items():
            per_model = {
                t: combine([costs[name, t, k, u] for k, u in selected.items()]) for t in models
            }
            best = min(p.cost for p in per_model.values())
            eligible = [t for t, p in per_model.items() if p.cost <= best * (1 + args.tie / 100)]
            winner = min(
                eligible, key=lambda t: (per_model[t].one, per_model[t].lpips, per_model[t].cost)
            )
            decision[name] = winner
            outcomes[name] = per_model[winner]
        summaries.append((combine(list(outcomes.values())), decision, outcomes))
    summaries.sort(key=lambda r: r[0].cost)
    _, selection, _ = summaries[0]
    print("Models                                  Both       2×       4×       1×    ΔdB   ΔLPIPS")
    for row, weight, _ in summaries[: args.limit]:
        profile = " ".join(
            f"{k}={v if v is not None else 'stock'}"
            for k, v in weight.items()
            if k.startswith("ay_")
        )
        print(f"{profile:<35}", cells(row))
    for name in teachers:
        chosen = selection[name]
        for t in teachers[name]:
            row = combine([costs[name, t, k, selection[f"ay_{k}"]] for k in sizes])
            label = f"{'*' if t == chosen else ' '} {name}={t if t is not None else 'stock'}"
            print(f"{label:<35}", cells(row))
    if args.output:
        if any(v is None for v in selection.values()):
            raise ValueError("A mixed stock selection cannot be exported as a tuned package")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = {name: {"run": run, "weights": "ema"} for name, run in selection.items()}
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("grid", type=Path)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--count", type=int, choices=(192, 1000), default=192)
    parser.add_argument("--missing", choices=("stock", "trial", "all"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[917])
    parser.add_argument(
        "--tie",
        type=float,
        default=0.0,
        help="Within this percent, prefer better standalone FID, then LPIPS",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if args.tie < 0 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError(args)
    compare(args)


if __name__ == "__main__":
    main()
