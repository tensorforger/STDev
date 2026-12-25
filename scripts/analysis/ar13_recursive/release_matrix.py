"""Report every clean stock-to-selection comparison from the live viewer or its archived tables."""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel import AXIS, HOLDOUT
from viewer import archived, summarize

NAMES = {
    "h3image": "MiniMax H3",
    "flux2": "FLUX.2",
    "wan21": "Wan 2.1",
    "dinac3": "dinac3_96",
    "flux1": "FLUX.1",
    "kvae30": "KVAE 3.0 2D",
    "sd35": "SD 3.5",
    "sd15": "SD 1.5",
    "sdxl": "SDXL",
    "ming": "Ming 0.2",
    "qwen": "Qwen 2.1",
    "ay": "Direct Ay",
}
MEASURES = (
    "patch_fid",
    "psnr",
    "alex_lpips",
    "fid",
    "phase_rms_levels",
    "color_shift_32",
    "latency_ms",
    "workspace_mib",
)
KEYS = ("source", "calls", "size", "factor", "translator", "upscaler", "weights")


def collect(data: dict, args: argparse.Namespace) -> list[dict]:
    """Require one stock and one designated candidate at every requested endpoint."""
    spec = json.loads(args.selection.read_text()) if args.selection else data["selection"]
    chosen = spec.get("models", spec)
    if not chosen:
        raise ValueError("Specify a checkpoint selection")
    split = HOLDOUT if args.holdout else AXIS
    evidence = {}
    for row in data["scores"]:
        if (row["dataset"], row["count"], row["seed"], row["variant"]) != (
            split,
            args.count,
            args.seed,
            "",
        ):
            continue
        key = tuple(row[k] for k in KEYS)
        if key in evidence:
            raise ValueError(key)
        evidence[key] = row
    result = []
    for source in args.sources:
        for calls in [0] if source == "ay" else args.calls:
            for factor in [2, 4] if source == "ay" or args.stock_translators else [1, 2, 4]:
                for size in [0] if factor == 1 else args.sizes:
                    t = chosen[f"{source}_{calls}"] if calls and not args.stock_translators else {}
                    u = chosen[f"ay_{size}"] if size else {}
                    weights = {part.get("weights", "ema") for part in (t, u) if part}
                    if len(weights) > 1:
                        if weights == {"peer_ema", "ema"} and t["run"] == u["run"]:
                            weights = {"peer_ema"}
                        else:
                            raise ValueError((t, u, "Use a public replay for mixed weight types"))
                    group = (source, calls, size, factor)
                    baseline = evidence[group + (None, None, "ema")]
                    key = group + (t.get("run"), u.get("run"), next(iter(weights)))
                    after = evidence[key]
                    item = dict(
                        dataset=split,
                        count=args.count,
                        seed=args.seed,
                        **dict(zip(KEYS, key, strict=True)),
                    )
                    for k in MEASURES:
                        item[k + "_stock"] = baseline[k]
                        item[k] = after[k]
                        item[k + "_delta"] = after[k] - baseline[k]
                    item["local_se"] = after.get("local_se")
                    item["ratio"] = after["patch_fid"] / baseline["patch_fid"]
                    result.append(item)
    return result


def summary(rows: list[dict]) -> list[str]:
    """Average ratios geometrically and take ordinary means of fidelity differences."""
    lines = [
        "| Input | Size | Scale | Lower | Patch FID | Δ dB | Δ LPIPS | ms before | ms after |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ay, size, factor in sorted({(r["source"] == "ay", r["size"], r["factor"]) for r in rows}):
        group = [
            r for r in rows if (r["source"] == "ay", r["size"], r["factor"]) == (ay, size, factor)
        ]
        ratio = statistics.geometric_mean(v["ratio"] for v in group)
        lower = sum(v["ratio"] < 1 for v in group)

        def mean(name: str) -> float:
            return statistics.mean(v[name] for v in group)

        values = [
            "Ay" if ay else "Translated",
            str(size) + "M" if size else "—",
            str(factor) + "×",
            f"{lower}/{len(group)}",
            f"{100 * (ratio - 1):+.2f}%",
            f"{mean('psnr_delta'):+.3f}",
            f"{mean('alex_lpips_delta'):+.5f}",
            f"{mean('latency_ms_stock'):.1f}",
            f"{mean('latency_ms'):.1f}",
        ]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def matrix(rows: list[dict], args: argparse.Namespace) -> list[str]:
    """Keep absolute changes readable by pairing stock and candidate in each cell."""
    fields = ([] if args.stock_translators else [(0, 1)]) + [
        (z, f) for z in args.sizes for f in (2, 4)
    ]
    header = ["Source", "Calls", "T", *[f"{z}M {f}×" if z else "1×" for z, f in fields]]
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    groups = {}
    for r in rows:
        ident = r["source"], r["calls"], r["translator"]
        values = groups.setdefault(ident, {})
        values[r["size"], r["factor"]] = f"{r['patch_fid_stock']:.3f} → {r['patch_fid']:.3f}"
    for (source, calls, t), values in groups.items():
        cells = [
            NAMES[source],
            str(calls or "—"),
            f"{t:04d}" if t is not None else "stock" if calls else "—",
        ]
        lines.append("| " + " | ".join(cells + [values.get(k, "—") for k in fields]) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--stock-translators", action="store_true")
    parser.add_argument("--count", type=int, choices=[192, 1000], default=1000)
    parser.add_argument("--seed", type=int, default=917)
    parser.add_argument(
        "--sizes", type=int, nargs="+", choices=(500, 100, 20), default=[500, 100, 20]
    )
    parser.add_argument("--calls", type=int, nargs="+", choices=(1, 4), default=[1, 4])
    parser.add_argument("--sources", nargs="+", choices=NAMES, default=list(NAMES))
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = collect(archived() if args.archive else summarize(), args)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    models = {r["size"]: r["upscaler"] for r in rows if r["size"]}
    tags = ", ".join(f"{size}M {run:04d}" for size, run in models.items())
    split = "4klsdb" if args.holdout else "Axis v1"
    weights = ", ".join(sorted({r["weights"] for r in rows}))
    print(
        f"{split}, {args.count} images, 1024² RGB, research sampler, seed {args.seed}, null HFF, guidance 1, Ay High, {weights.upper()}. U runs {tags}."
    )
    print()
    if args.stock_translators:
        print("Only the upscaler changes. Each translator stays at the released weights.\n")
    print(*summary(rows), sep="\n")
    print("\nSteppe 2.0 → AR13 patch FID at matching call count and size.\n")
    print(*matrix(rows, args), sep="\n")


if __name__ == "__main__":
    main()
