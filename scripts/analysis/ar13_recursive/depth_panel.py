"""Paired changes versus one common upscaler with the released translator fixed."""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel import AXIS, HOLDOUT, Chain, measurements, spelling


def path(name: str, source: str, args: argparse.Namespace) -> Chain:
    """Select a single student and keep translation at the release weights."""
    number, _, weights = name.partition(":")
    if number in ("stock", "-"):
        return Chain(source, args.calls, args.size)
    return Chain(source, args.calls, args.size, None, int(number), weights or "ema")


def compare(args: argparse.Namespace) -> list[str]:
    records = {
        spelling(**r["route"]): r
        for r in measurements(HOLDOUT if args.holdout else AXIS, args.count)
    }
    choices = list(dict.fromkeys([args.reference, *args.runs]))
    points = [
        (factor, source, seed)
        for factor in args.factors
        for source in args.sources
        for seed in args.seeds
    ]
    groups = {}
    missing = {}
    for name in choices:
        group = {}
        for point in points:
            factor, source, seed = point
            key = path(name, source, args).endpoint(factor, "", seed)
            if key not in records:
                missing[key] = None
            else:
                group[point] = records[key]
        groups[name] = group
    if args.missing:
        return list(missing)
    if missing:
        raise ValueError(f"Missing {len(missing)} endpoints including {next(iter(missing))}")
    headers = [
        "U",
        *[str(f) + "×" for f in args.factors],
        "All",
        "Δ dB",
        "Δ LPIPS",
        "Grid RMS",
        "Bias",
    ]
    output = ["| " + " | ".join(headers) + " |", "|---|" + "---:|" * (len(headers) - 1)]
    baseline = groups[args.reference]
    for label, group in groups.items():

        def fid(subset: list[tuple]) -> str:
            if args.absolute:
                return f"{statistics.geometric_mean(group[p]['patch_fid'] for p in subset):.4f}"
            values = [group[p]["patch_fid"] / baseline[p]["patch_fid"] for p in subset]
            return f"{statistics.geometric_mean(values) - 1:+.2%}"

        def metric(key: str, change: bool = True) -> float:
            return statistics.mean(
                group[p][key] - (baseline[p][key] if change else 0) for p in points
            )

        cells = [
            label,
            *[fid([p for p in points if p[0] == f]) for f in args.factors],
            fid(points),
            f"{metric('psnr'):+.3f}",
            f"{metric('alex_lpips'):+.5f}",
            f"{metric('phase_rms_levels', False):.3f}",
            f"{metric('color_bias', False):.3f}",
        ]
        output.append("| " + " | ".join(cells) + " |")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, choices=(192, 1000), default=192)
    parser.add_argument("--sources", nargs="+", default=["h3image", "flux2"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[917])
    parser.add_argument(
        "--factors", nargs="+", type=int, choices=(2, 4, 8, 16), default=[2, 4, 8, 16]
    )
    parser.add_argument("--size", type=int, choices=(20, 100, 500), default=100)
    parser.add_argument("--calls", type=int, choices=(1, 4), default=1)
    parser.add_argument("--runs", nargs="+", required=True, help="Run or run:weights, or stock")
    parser.add_argument("--reference", default="stock")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--absolute", action="store_true")
    parser.add_argument("--missing", action="store_true")
    args = parser.parse_args()
    for collection in (args.sources, args.seeds, args.factors):
        if len(set(collection)) != len(collection):
            parser.error("Every comparison needs unique sources, seeds and factors")
    print(*compare(args), sep="\n")


if __name__ == "__main__":
    main()
