"""Separate translator and upscaler effects with matched stock, two single swaps and the full pair."""

import argparse
import json
import math
import statistics
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel import AXIS, HOLDOUT, Chain, measurements, spelling


def effects(stock: float, translator: float, upscaler: float, both: float) -> list[float]:
    """Return marginal changes, crossed interaction and two order-averaged contributions."""
    if min(stock, translator, upscaler, both) <= 0:
        raise ValueError("Positive patch FIDs are required")
    return [
        both / stock - 1,
        both / translator - 1,
        both / upscaler - 1,
        both * stock / (translator * upscaler) - 1,
        math.log(translator / stock * both / upscaler) / 2,
        math.log(upscaler / stock * both / translator) / 2,
    ]


def swaps(chain: Chain, reference: dict | None = None) -> tuple[Chain, Chain, Chain, Chain]:
    if chain.translator is None or chain.upscaler is None or chain.source == "ay":
        raise ValueError(chain)
    origin = Chain(chain.source, chain.calls, chain.size)
    if reference is not None:
        translator = reference[f"{chain.source}_{chain.calls}"]
        upscaler = reference[f"ay_{chain.size}"]
        if any(
            entry.get("weights", "ema") != "ema" for entry in (translator, upscaler)
        ) or chain.weights not in ("ema", "peer_ema"):
            raise ValueError("A trained reference requires EMA checkpoints")
        origin = replace(origin, translator=translator["run"], upscaler=upscaler["run"])
    return (
        origin,
        replace(chain, upscaler=origin.upscaler),
        replace(chain, translator=origin.translator, weights=chain.weights.removeprefix("peer_")),
        chain,
    )


def analyze(args: argparse.Namespace) -> None:
    reference = json.loads(args.against.read_text()) if args.against else None
    if reference is not None:
        reference = reference.get("models", reference)
    records = {
        spelling(**r["route"]): r["patch_fid"]
        for r in measurements(HOLDOUT if args.holdout else AXIS, args.count)
    }
    missing = {}
    result = []
    for pair in args.pairs:
        source, calls, size, t, u, *extra = pair.split(":")
        chain = Chain(source, int(calls), int(size), int(t), int(u), *extra)
        alternatives = swaps(chain, reference)
        for factor in args.factors:
            rows = []
            for seed in args.seeds:
                keys = [choice.endpoint(factor, args.variant, seed) for choice in alternatives]
                if not all(k in records for k in keys):
                    for i, key in enumerate(keys):
                        if key not in records:
                            missing[key] = "stock" if i == 0 and reference is None else "trial"
                    continue
                rows.append([records[key] for key in keys])
            if len(rows) != len(args.seeds):
                continue
            values = [statistics.geometric_mean(v) for v in zip(*rows, strict=True)]
            stats = effects(*values)
            if abs(sum(stats[-2:]) - math.log1p(stats[0])) > 1e-8:
                raise ArithmeticError(stats)
            result.append((pair, factor, values, stats))
    if args.missing:
        for k, v in missing.items():
            if v == args.missing:
                print(k)
        return
    if missing and not args.partial:
        raise ValueError(f"Missing {len(missing)} routes, including {next(iter(missing))}")
    base = "Start" if args.against else "Stock"
    print(
        f"| Source / calls / M / T / U | Scale | {base} | T | U | T+U | Δ | U after T | T after U | Interaction | T log | U log |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, scale, values, changes in result:
        cells = [
            key,
            f"{scale}×",
            *[f"{v:.4f}" for v in values],
            *[f"{v * 100:+.1f}%" for v in changes[:4]],
            *[f"{v * 100:+.2f}" for v in changes[4:]],
        ]
        print("| " + " | ".join(cells) + " |")
    if missing:
        print(f"\nExcluded incomplete comparisons due to {len(missing)} missing routes.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", nargs="+", required=True, help="source:calls:size:T:U[:weights]")
    parser.add_argument(
        "--against", type=Path, help="Swap against a given EMA selection in place of stock"
    )
    parser.add_argument("--count", type=int, choices=(192, 1000), default=192)
    parser.add_argument("--seeds", type=int, nargs="+", default=(917,))
    parser.add_argument("--factors", type=int, nargs="+", choices=(2, 4), default=(2, 4))
    parser.add_argument("--variant", default="")
    parser.add_argument("--missing", choices=("trial", "stock"))
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    if args.variant and not args.variant.startswith("_"):
        args.variant = "_" + args.variant
    analyze(args)


if __name__ == "__main__":
    main()
