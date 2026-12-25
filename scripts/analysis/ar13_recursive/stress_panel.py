"""Separate general model improvement from extra gains on damaged versions of the same inputs."""

import argparse
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel import AXIS, HOLDOUT, Chain, measurements, parse, spelling


@dataclass(frozen=True)
class Difference:
    """A matched comparison at fixed seed, count, input, source, scale and size."""

    ratio: float
    db: float
    lpips: float

    @classmethod
    def between(cls, reference: dict, target: dict) -> "Difference":
        return cls(
            target["patch_fid"] / reference["patch_fid"],
            target["psnr"] - reference["psnr"],
            target["alex_lpips"] - reference["alex_lpips"],
        )

    def adjusted(self, clean: "Difference") -> "Difference":
        return Difference(self.ratio / clean.ratio, self.db - clean.db, self.lpips - clean.lpips)


def collect(args: argparse.Namespace) -> tuple[dict, list[str]]:
    """Reject unbalanced comparisons rather than silently dropping a hard case."""
    data = {
        spelling(**r["route"]): r
        for r in measurements(HOLDOUT if args.holdout else AXIS, args.count)
    }
    observations = defaultdict(dict)
    missing = {}
    for spec in args.changes:
        label, source, calls, size, first_t, first_u, last_t, last_u, *weights = spec.split(":")
        control = Chain(source, int(calls), int(size), parse(first_t), parse(first_u))
        trial = Chain(source, int(calls), int(size), parse(last_t), parse(last_u), *weights)
        for factor in args.factors:
            for seed in args.seeds:
                identity = (source, int(calls), int(size), factor, seed)
                if identity in observations[label]:
                    raise ValueError((spec, identity, "Duplicate observation"))
                changes = {}
                for name in ["clean", *args.variants]:
                    variant = "" if name == "clean" else "_" + name
                    a, b = [x.endpoint(factor, variant, seed) for x in (control, trial)]
                    for key in (a, b):
                        if key not in data:
                            missing[key] = None
                    if a in data and b in data:
                        changes[name] = Difference.between(data[a], data[b])
                observations[label][identity] = changes
    return observations, list(missing)


def average(rows: list[Difference]) -> Difference:
    return Difference(
        statistics.geometric_mean(r.ratio for r in rows),
        statistics.mean(r.db for r in rows),
        statistics.mean(r.lpips for r in rows),
    )


def percentage(result: Difference) -> str:
    return f"{100 * (result.ratio - 1):+.2f}%"


def table(groups: dict, variants: list[str]) -> list[str]:
    columns = [
        "Change",
        "Sources",
        "Clean",
        *variants,
        "Damaged",
        "Adjusted Δ",
        "Δ dB",
        "Extra dB",
        "Δ LPIPS",
        "Extra LPIPS",
    ]
    result = ["| " + " | ".join(columns) + " |", "|---|---|" + "---:|" * (len(columns) - 2)]
    for label, records in groups.items():
        entries = list(records.values())
        sources = sorted({k[0] for k in records})
        mean = [average([x[name] for x in entries]) for name in ["clean", *variants]]
        damaged = average(mean[1:])
        adjusted = damaged.adjusted(mean[0])
        fields = [
            label,
            ", ".join(sources),
            *[percentage(x) for x in mean],
            percentage(damaged),
            percentage(adjusted),
            f"{damaged.db:+.3f}",
            f"{adjusted.db:+.3f}",
            f"{damaged.lpips:+.5f}",
            f"{adjusted.lpips:+.5f}",
        ]
        result.append("| " + " | ".join(fields) + " |")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--changes",
        nargs="+",
        required=True,
        help="group:source:calls:size:T0:U0:T1:U1[:weights] with - for stock",
    )
    parser.add_argument("--count", type=int, choices=(192, 1000), default=192)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--factors", nargs="+", type=int, choices=(2, 4), default=(2, 4))
    parser.add_argument("--seeds", nargs="+", type=int, default=[917])
    parser.add_argument("--variants", nargs="+", default=["mild", "noisy", "jpeg", "relay"])
    parser.add_argument("--missing", action="store_true")
    args = parser.parse_args()
    if "clean" in args.variants or len(set(args.variants)) != len(args.variants):
        parser.error("Supply distinct corruptions without clean")
    observations, missing = collect(args)
    if args.missing:
        if missing:
            print(*missing, sep="\n")
        return
    if missing:
        raise ValueError(f"{len(missing)} unmeasured routes. Run with --missing")
    print(*table(observations, args.variants), sep="\n")


if __name__ == "__main__":
    main()
