"""Compare how much more the same upscaler helps on translated inputs or longer chains."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_panel import Inputs, differences, pool
from panel import AXIS, HOLDOUT, Chain
from release_matrix import NAMES


def subtract(after: dict, before: dict) -> dict:
    """Subtract log ratios and their influences before averaging, preserving pairing by image."""
    if set(after) != set(before):
        raise ValueError("Incompatible scores")
    return {key: after[key] - before[key] for key in after}


def effects(data: dict, factors: list[int]) -> dict:
    """Compare improvements at a shared terminal resolution, with a matched direct Ay row."""
    if len(set(factors)) != len(factors) or sorted(factors) != factors:
        raise ValueError(factors)
    groups = defaultdict(list)
    seen = set()
    for (source, calls, size, factor), change in data.items():
        if factor not in factors:
            raise ValueError(factor)
        scheme = f"{factor}x"
        family = "ay" if source == "ay" else "translated"
        levels = [family, f"{family} {size}M"]
        if source != "ay":
            levels.extend([source, f"T{calls}"])
            direct = data["ay", 1, size, factor]
            extra = subtract(change, direct)
            for label in levels:
                groups[f"{label} vs Ay {scheme}"].append(extra)
        if factor // 2 not in factors:
            continue
        previous = data[source, calls, size, factor // 2]
        diff = subtract(change, previous)
        ratio = f"{scheme} vs {factor // 2}x"
        for label in levels:
            groups[f"{label} {ratio}"].append(diff)
        if source != "ay":
            spread = subtract(direct, data["ay", 1, size, factor // 2])
            for label in levels:
                groups[f"{label} vs Ay {ratio}"].append(subtract(diff, spread))
            seen.add((size, factor))
    if not seen:
        raise ValueError("Need at least two adjacent scales with translated and direct Ay inputs")
    return {key: pool(rows) for key, rows in sorted(groups.items())}


def compare(args: argparse.Namespace) -> dict:
    """Use only released translation and one upscaler family at the specified checkpoint."""
    spec = json.loads(args.selection.read_text())
    choices = spec.get("models", spec)
    inputs = Inputs(HOLDOUT if args.holdout else AXIS)
    data = {}
    paths = {}
    for size in args.sizes:
        model = choices[f"ay_{size}"]
        for source in [*args.sources, "ay"]:
            for calls in [1] if source == "ay" else args.calls:
                chain = Chain(source, calls, size, None, model["run"], model.get("weights", "ema"))
                for factor in args.factors:
                    keys = [chain.endpoint(factor, "", 917, control) for control in (True, False)]
                    point = (source, calls, size, factor)
                    if point in data:
                        raise ValueError(point)
                    data[point] = differences(*(inputs.get(k) for k in keys))
                    paths[":".join(map(str, point))] = keys
    return dict(dataset=inputs.dataset, routes=paths, groups=effects(data, args.factors))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 100, 500])
    parser.add_argument("--calls", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--sources", nargs="+", default=[k for k in NAMES if k != "ay"])
    parser.add_argument("--factors", type=int, nargs="+", choices=(2, 4, 8, 16), default=[2, 4])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = compare(args)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(
        "| Change in improvement | Pairs | Extra patch FID change ± SE | Extra dB | Extra LPIPS |"
    )
    print("|---|---:|---:|---:|---:|")
    for key, row in results["groups"].items():
        if key.startswith(("translated ", "ay ")) and "M " not in key:
            print(
                f"| {key} | {row['routes']} | {row['percent']:+.2f}% ± {row['percent_local_se']:.2f} |"
                f" {row['psnr_change']:+.3f} | {row['lpips_change']:+.5f} |"
            )


if __name__ == "__main__":
    main()
