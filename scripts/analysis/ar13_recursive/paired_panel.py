"""Paired image sensitivity for a complete family, including correlations between routes."""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import ANALYSIS, REAL, SPLITS, Distribution, influence
from panel import AXIS, HOLDOUT, Chain, select, spelling


class Inputs:
    """Resolve only the fixed 1k renderings with per-image patch features."""

    def __init__(self, dataset: str) -> None:
        self.dataset = dataset
        self.folder = ANALYSIS / "paired" / dataset
        self.folder.mkdir(parents=True, exist_ok=True)
        self.distribution = None
        self.catalog = {}
        for path in sorted(ANALYSIS.glob(f"*/{dataset}/1000/*.json")):
            if path.name == "metrics.json":
                continue
            record = json.loads(path.read_text())
            if "route" not in record:
                continue
            if record["dataset"] != dataset or record["count"] != 1000:
                raise ValueError(path)
            key = spelling(**record["route"])
            if (
                key in self.catalog
                and abs(self.catalog[key][1]["patch_fid"] - record["patch_fid"]) > 0.001
            ):
                raise ValueError((key, self.catalog[key][0], path))
            if (
                key not in self.catalog
                or path.with_suffix(".safetensors").stat().st_size > 100000000
            ):
                self.catalog[key] = path, record

    def get(self, key: str) -> dict:
        if key not in self.catalog:
            raise KeyError(key)
        path, record = self.catalog[key]
        if not (self.folder / (path.stem + ".safetensors")).exists() and self.distribution is None:
            real = load_file(REAL / SPLITS[self.dataset] / "real.safetensors")
            self.distribution = Distribution.from_samples(real["features"])
        values = influence(path, self.distribution, record, self.folder)
        if any(values[name].shape != (1000,) for name in ("influence", "psnr", "alex_lpips")):
            raise ValueError(key)
        return values


def differences(a: dict, b: dict) -> dict:
    """Use first-order relative differences on the same images for the log ratio."""
    start, end = (float(v["patch_fid"].item()) for v in (a, b))
    return dict(
        log_ratio=math.log(end / start),
        log_effect=b["influence"] / end - a["influence"] / start,
        psnr=b["psnr"] - a["psnr"],
        lpips=b["alex_lpips"] - a["alex_lpips"],
    )


def pool(rows: list[dict]) -> dict:
    """Combine matched scores across calls, models, scales and seeds before taking a standard error."""
    means = {name: np.mean([r[name] for r in rows], axis=0) for name in rows[0]}
    ratio = math.exp(means["log_ratio"])

    def error(name: str) -> float:
        values = means[name]
        return float(values.std(ddof=1) / math.sqrt(len(values)))

    psnr = means["psnr"]
    lpips = means["lpips"]
    return dict(
        routes=len(rows),
        lower_fid=sum(r["log_ratio"] < 0 for r in rows),
        percent=100 * (ratio - 1),
        percent_local_se=100 * ratio * error("log_effect"),
        psnr_change=float(psnr.mean()),
        psnr_local_se=error("psnr"),
        lpips_change=float(lpips.mean()),
        lpips_local_se=error("lpips"),
        images_losing_db=int(np.sum(psnr < -1.0)),
        images_with_worse_lpips=int(np.sum(lpips > 0)),
        images_above_lpips_delta_02=int(np.sum(lpips > 0.02)),
        worst_lpips_images=lpips.argsort()[-5:][::-1].tolist(),
    )


def compare(args: argparse.Namespace) -> dict:
    inputs = Inputs(HOLDOUT if args.holdout else AXIS)
    candidates = select(args)
    if not candidates:
        raise ValueError("No routes selected")
    if args.against:
        controls = []
        for candidate in candidates:
            reference = argparse.Namespace(**vars(args))
            reference.pairs = None
            reference.selection = args.against
            reference.stock_upscalers = False
            reference.stock_translators = False
            reference.sources = [candidate.source]
            reference.calls = [candidate.calls]
            reference.sizes = [candidate.size]
            controls.extend(select(reference))
    else:
        controls = [Chain(c.source, c.calls, c.size) for c in candidates]
    seen = set()
    groups = defaultdict(list)
    for chain, control in zip(candidates, controls, strict=True):
        for factor in args.factors:
            if factor == 1 and chain.source == "ay":
                continue
            for seed in args.seeds:
                keys = tuple(c.endpoint(factor, args.variant, seed) for c in (control, chain))
                if keys in seen:
                    continue
                seen.add(keys)
                row = differences(*(inputs.get(k) for k in keys))
                prefix = "ay" if chain.source == "ay" else "translated"
                labels = [f"{prefix} {factor}x"]
                if factor > 1:
                    labels.append(f"{prefix} {chain.size}M {factor}x")
                    if factor in (2, 4) and {2, 4}.issubset(args.factors):
                        labels.append(f"{prefix} 2x+4x")
                    if factor in (8, 16) and {8, 16}.issubset(args.factors):
                        labels.append(f"{prefix} 8x+16x")
                if prefix == "translated":
                    labels += [f"T{chain.calls} {factor}x", f"{chain.source} {factor}x"]
                for k in labels:
                    groups[k].append(row)
    return dict(
        dataset=inputs.dataset,
        routes=sorted(seen),
        groups={k: pool(rows) for k, rows in sorted(groups.items())},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--selection", type=Path)
    selected.add_argument("--pairs", nargs="+")
    parser.add_argument(
        "--against", type=Path, help="Alternative reference family. Defaults to released weights."
    )
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--sizes", nargs="+", type=int, default=[100])
    parser.add_argument("--calls", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[917])
    parser.add_argument("--variant", default="")
    parser.add_argument(
        "--factors", nargs="+", type=int, choices=(1, 2, 4, 8, 16), default=[1, 2, 4]
    )
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--stock-upscalers", action="store_true")
    parser.add_argument("--stock-translators", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.variant:
        args.variant = "_" + args.variant.lstrip("_")
    result = compare(args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Panel                Lower     Patch FID ± SE (pp)       ΔdB      ΔLPIPS    Images > +.02 LPIPS"
    )
    for key, values in result["groups"].items():
        print(
            f"{key:<20} {values['lower_fid']:3d}/{values['routes']:<3d}    "
            f"{values['percent']:+6.2f}% ± {values['percent_local_se']:5.2f}     "
            f"{values['psnr_change']:+7.3f}     {values['lpips_change']:+.5f}        "
            f"{values['images_above_lpips_delta_02']:4d}"
        )


if __name__ == "__main__":
    main()
