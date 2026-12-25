"""Make matched AR13 comparisons, or list the exact route arguments still needed for one."""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scores import measurements, parse
from table import originals, route_key

AXIS = "axis_v1_1k_recursive"
HOLDOUT = "taiga_holdout_4klsdb_1k"


@dataclass(frozen=True, order=True)
class Chain:
    """The translator, the upscaler used at both magnifications and the sampling controls."""

    source: str
    calls: int
    size: int
    translator: int | None = None
    upscaler: int | None = None
    weights: str = "ema"

    def endpoint(self, factor: int, variant: str, seed: int, control: bool = False) -> str:
        """Full command-line identifier including empty fields and a common seed."""
        t = None if control or self.source == "ay" else self.translator
        u = None if control or factor == 1 else self.upscaler
        calls = 1 if self.source == "ay" else self.calls
        size = self.size if factor > 1 else 100
        kind = "ema" if t is None and u is None else self.weights
        return spelling(self.source, factor, calls, size, t, u, variant, seed, kind)


def spelling(
    source: str,
    factor: int,
    calls: int,
    size: int,
    translator: int | None,
    upscaler: int | None,
    variant: str,
    seed: int,
    weights: str,
) -> str:
    """Ignore unused size and translator fields at the identity endpoints."""
    if factor == 1:
        size, upscaler = 100, None
    if source == "ay":
        calls, translator = 1, None
    if upscaler is None and translator is None:
        weights = "ema"
    fields = [source, factor, calls, size, translator, upscaler, variant, seed, weights]
    return ":".join("-" if value is None else str(value) for value in fields)


def select(args: argparse.Namespace) -> list[Chain]:
    """Load an explicit chain list or the exact 25-model package selector."""
    chains = []
    if args.pairs:
        for value in args.pairs:
            source, calls, size, t, u, *extra = value.split(":")
            chains.append(Chain(source, int(calls), int(size), parse(t), parse(u), *extra))
        return chains
    if args.selection:
        manifest = json.loads(args.selection.read_text())
        spec = manifest.get("models", manifest)
        sources = args.sources or sorted({key.rsplit("_", 1)[0] for key in spec})
    else:
        spec = {}
        sources = args.sources
    for source in sources:
        for calls, size in product((1,) if source == "ay" else args.calls, args.sizes):
            t, u = f"{source}_{calls}", f"ay_{size}"
            if args.selection:
                if source != "ay" and t not in spec and not args.stock_translators:
                    raise KeyError(t)
                if u not in spec and not args.stock_upscalers and max(args.factors) > 1:
                    raise KeyError(u)
            translator = {} if args.stock_translators or source == "ay" else spec.get(t, {})
            upscaler = {} if args.stock_upscalers else spec.get(u, {})
            weights = {
                item.get("weights", "ema") for item in (translator, upscaler) if "run" in item
            }
            if len(weights) > 1:
                raise ValueError("Mixed EMA and raw weights need a separate release replay")
            chains.append(
                Chain(
                    source,
                    calls,
                    size,
                    translator.get("run"),
                    upscaler.get("run"),
                    next(iter(weights), "ema"),
                )
            )
    return chains


def extract(args: argparse.Namespace) -> tuple[list[dict], list[str]]:
    """Resolve outcomes against the identical split, seed, input corruption, size and solver."""
    controls = originals()
    rows = measurements(HOLDOUT if args.holdout else AXIS, args.count)
    scores = {spelling(**row["route"]): row for row in rows}
    missing = {}
    results = {}
    for chain, variant, seed, factor in product(
        select(args), args.variants, args.seeds, args.factors
    ):
        if chain.source == "ay" and factor == 1:
            continue
        variant = "" if variant in ("", "clean") else "_" + variant.lstrip("_")
        a = chain.endpoint(factor, variant, seed, True)
        b = chain.endpoint(factor, variant, seed)
        for key in [a] if args.controls else [b]:
            if key not in scores:
                missing[key] = None
        if args.controls or b not in scores:
            continue
        record = scores[b]
        stock = controls.get(route_key(record))
        if not stock:
            if not args.missing:
                missing[a] = None
            continue
        prediction = record["patch_fid"]
        reference = stock["patch_fid"]
        row = {
            **record["route"],
            "dataset": record["dataset"],
            "count": record["count"],
            "stock": reference,
            "patch_fid": prediction,
            "percent": 100 * (prediction / reference - 1),
        }
        if factor == 1:
            row.update(size=0, upscaler=None)
        if chain.source == "ay":
            row.update(calls=0, translator=None)
        for name in (
            "psnr",
            "alex_lpips",
            "fid",
            "color_shift_32",
            "flat_rms_levels",
            "phase_rms_levels",
            "boundary_ratio_16",
            "latency_ms",
            "workspace_mib",
        ):
            row[name] = record[name]
            row[name + "_change"] = record[name] - stock[name]
        results[b] = row
    return list(results.values()), list(missing)


def table(rows: list[dict]) -> str:
    lines = [
        "| Source | Calls | M | T | U | Scale | Input | Stock | Patch FID | Δ | PSNR | Δ dB | LPIPS | Δ LPIPS | ms |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        fields = [
            row["source"],
            row["calls"] or "—",
            row["size"] or "—",
            *["—" if row[k] is None else f"{row[k]:04d}" for k in ("translator", "upscaler")],
            f"{row['factor']}×",
            row["variant"][1:] or "clean",
            f"{row['stock']:.4f}",
            f"{row['patch_fid']:.4f}",
            f"{row['percent']:+.1f}%",
            f"{row['psnr']:.2f}",
            f"{row['psnr_change']:+.2f}",
            f"{row['alex_lpips']:.4f}",
            f"{row['alex_lpips_change']:+.4f}",
            f"{row['latency_ms']:.1f}",
        ]
        if row["seed"] != 917:
            fields[6] += f" s{row['seed']}"
        if row["weights"] != "ema":
            fields[6] += " " + row["weights"]
        lines.append("| " + " | ".join(map(str, fields)) + " |")
    return "\n".join(lines)


def aggregate(rows: list[dict]) -> None:
    """Report the geometric mean relative to exact controls, keeping Ay and each scale separate."""
    groups = defaultdict(list)
    for row in rows:
        label = "Ay" if row["source"] == "ay" else "Translated"
        groups[(label, row["calls"], row["size"], row["factor"], row["variant"] or "clean")].append(
            row
        )
    for key, entries in sorted(groups.items()):
        ratio = statistics.geometric_mean(r["patch_fid"] / r["stock"] for r in entries)
        count = sum(r["percent"] < 0 for r in entries)
        psnr, lpips = [
            statistics.mean(r[k + "_change"] for r in entries) for k in ("psnr", "alex_lpips")
        ]
        print(
            *key,
            f"{count}/{len(entries)} lower, {100 * (ratio - 1):+.2f}% patch FID, {psnr:+.3f} dB, {lpips:+.5f} LPIPS",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", nargs="+", help="source:calls:size:T:U[:weights], '-' for stock")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--sizes", nargs="+", type=int, default=[100])
    parser.add_argument("--factors", nargs="+", type=int, choices=(1, 2, 4), default=[1, 2, 4])
    parser.add_argument("--calls", nargs="+", type=int, choices=(1, 4), default=[1, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[917])
    parser.add_argument("--variants", nargs="+", default=["clean"])
    parser.add_argument("--stock-translators", action="store_true")
    parser.add_argument("--stock-upscalers", action="store_true")
    parser.add_argument("--controls", action="store_true", help="List only missing controls")
    parser.add_argument("--missing", action="store_true", help="List only missing predictions")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--count", type=int, choices=(192, 1000), default=1000)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if not (args.sources or args.selection or args.pairs):
        parser.error("Specify source names, a package selection or individual pairs")
    rows, missing = extract(args)
    if args.missing or args.controls:
        if missing:
            print(*missing, sep="\n")
        return
    if missing and not args.partial:
        raise FileNotFoundError(missing)
    if missing:
        print(len(missing), "missing", file=sys.stderr)
    if not rows:
        raise ValueError("No paired measurements")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.aggregate:
        aggregate(rows)
    else:
        print(table(rows))


if __name__ == "__main__":
    main()
