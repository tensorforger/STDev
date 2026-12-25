"""Compare native size, 2× and 4× on exactly matched candidates and sampling seeds."""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from table import ANALYSIS, RUNS, originals, route_key


def measurements(dataset: str, count: int) -> list[dict]:
    """Deduplicate the research sampler separately from the public loader."""
    paths = list(ANALYSIS.glob(f"*/{dataset}/{count}/*.json"))
    paths.extend(RUNS.glob("run_*/benchmark/*.json"))
    seen = {}
    for path in paths:
        if path.name == "metrics.json":
            continue
        row = json.loads(path.read_text())
        if row.get("dataset") != dataset or row.get("count") != count or "route" not in row:
            continue
        key = json.dumps(row["route"], sort_keys=True)
        if key in seen and abs(row["patch_fid"] - seen[key]["patch_fid"]) > 0.01:
            raise ValueError((path, row["patch_fid"], seen[key]["patch_fid"]))
        seen[key] = row
    return list(seen.values())


def rank(args: argparse.Namespace) -> list[dict]:
    """Rank the equally weighted paired FID ratios for both magnifications. Report missing rows."""
    controls = originals()
    dataset = "taiga_holdout_4klsdb_1k" if args.holdout else "axis_v1_1k_recursive"
    data = measurements(dataset, args.count)
    groups = defaultdict(dict)
    single = {}
    for row in data:
        route = row["route"]
        if (
            route["source"] not in args.sources
            or route["variant"]
            or route["seed"] not in args.seeds
        ):
            continue
        if route["source"] != "ay" and route["calls"] not in args.calls:
            continue
        common = (route["source"], route["calls"], route["translator"], route["weights"])
        if route["factor"] == 1:
            single[common, route["seed"]] = row
        elif route["size"] in args.sizes:
            key = (common, route["size"], route["upscaler"])
            groups[key][route["factor"], route["seed"]] = row
    entries = []
    for (common, size, upscaler), cases in groups.items():
        source, calls, translator, weights = common
        if args.translators is not None and translator not in args.translators:
            continue
        if args.upscalers is not None and upscaler not in args.upscalers:
            continue
        rows = []
        summary = dict(
            source=source,
            calls=calls,
            size=size,
            translator=translator,
            upscaler=upscaler,
            weights=weights,
        )
        for scale in (1, 2, 4):
            items = [
                (single.get((common, seed)) if scale == 1 else cases.get((scale, seed)))
                for seed in args.seeds
            ]
            if not all(items):
                continue
            summary[f"fid_{scale}"] = statistics.mean(d["patch_fid"] for d in items)
            if scale > 1:
                rows.extend(items)
        if not all(f"fid_{s}" in summary for s in args.scales):
            continue
        rows = [d for d in rows if d["route"]["factor"] in args.scales]
        if not rows or any(route_key(item) not in controls for item in rows):
            continue
        paired = [(item, controls[route_key(item)]) for item in rows]
        summary["score"] = statistics.geometric_mean(
            x["patch_fid"] / y["patch_fid"] for x, y in paired
        )
        summary["psnr"] = statistics.mean(x["psnr"] - y["psnr"] for x, y in paired)
        summary["lpips"] = statistics.mean(x["alex_lpips"] - y["alex_lpips"] for x, y in paired)
        entries.append(summary)
    return sorted(entries, key=lambda d: (d["source"], d["calls"], d["size"], d["score"]))


def parse(value: str) -> int | None:
    return None if value in ("-", "stock") else int(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--calls", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--sizes", nargs="+", type=int, default=[100])
    parser.add_argument("--count", choices=(192, 1000), type=int, default=192)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[917])
    parser.add_argument("--scales", nargs="+", type=int, choices=(2, 4), default=[2, 4])
    parser.add_argument("--translators", type=parse, nargs="+")
    parser.add_argument("--upscalers", type=parse, nargs="+")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    totals = defaultdict(int)
    entries = rank(args)
    if args.json:
        print(json.dumps(entries, indent=2))
        return
    print("Source  Calls   M    T    U  Weights    1×      2×      4×   Rel.FID    ΔdB   ΔLPIPS")
    for row in entries:
        key = (row["source"], row["calls"], row["size"])
        totals[key] += 1
        if totals[key] > args.limit:
            continue
        models = " ".join(
            "  — " if i is None else f"{i:04d}" for i in (row["translator"], row["upscaler"])
        )
        values = " ".join(
            f"{row['fid_' + str(s)]:7.3f}" if "fid_" + str(s) in row else "      —"
            for s in (1, 2, 4)
        )
        print(
            f"{key[0]:8} {key[1]:4d} {key[2]:4d} {models} {row['weights']:>6}   {values} {100 * (row['score'] - 1):+7.1f}% {row['psnr']:+6.2f} {row['lpips']:+8.4f}"
        )


if __name__ == "__main__":
    main()
