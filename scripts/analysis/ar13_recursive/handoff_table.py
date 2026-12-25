"""Estimate the contributions of earlier and final upscaler weights at matched noise and inputs."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from stdev.paths import EXPORTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from public_deltas import REAL, SPLITS, Distribution, find, influence
from public_panel import ANALYSIS, AXIS, COMMIT, HOLDOUT, Case, results


def contrast(data: list[dict], weights: list[float]) -> dict:
    """Paired linear contrast over the four paths, allowing for their shared reference images."""
    if len(data) != 4 or len(weights) != 4 or sum(weights):
        raise ValueError(weights)
    out = {}
    for metric in ("influence", "patch_fid", "psnr", "alex_lpips"):
        values = np.stack([d[metric] for d in data], 0)
        delta = np.asarray(weights) @ values
        if metric == "influence":
            out["local_se"] = float(delta.std(ddof=1) / math.sqrt(len(delta)))
        else:
            out[metric] = float(delta.mean())
    return out


def table(args: argparse.Namespace) -> list[dict]:
    """For each source and depth compare stock and recursive prefixes and the last pass separately."""
    split = HOLDOUT if args.holdout else AXIS
    base = json.loads((ANALYSIS / "release_control/manifest.json").read_text())
    trial = json.loads((args.release / "manifest.json").read_text())
    if (
        trial["runtime"] != COMMIT
        or base["runtime"] != COMMIT
        or base["ayvae_sha256"] != trial["ayvae_sha256"]
    ):
        raise ValueError("Inconsistent runtime or codec")
    control = results("deployment", split, base["models"], trial["models"])
    changed = results(args.label, split, base["models"], trial["models"])
    real = Distribution.from_samples(
        load_file(REAL / SPLITS[split] / "real.safetensors")["features"]
    )
    output = []
    for spec in args.cases:
        source, size, factor = spec.split(":")
        released = Case.parse(spec + ":control")
        recursive = Case.parse(spec + ":upscaler")
        n = int(factor).bit_length() - 1
        if int(factor) != 2**n or n not in (2, 3, 4):
            raise ValueError(factor)
        expected = dict(
            **control[released]["files"], replacement=changed[recursive]["files"]["upscaler"]
        )
        if control[released]["files"].get("translator") != changed[recursive]["files"].get(
            "translator"
        ):
            raise ValueError("Unexpected translator")
        cells = {}
        samples = []
        for first, last in (("S", "S"), ("S", "R"), ("R", "S"), ("R", "R")):
            steps = first * (n - 1) + last
            if first == last:
                record = changed[recursive] if first == "R" else control[released]
                folder = args.label if first == "R" else "deployment"
                path = find(folder, record)
                if not path:
                    raise FileNotFoundError((folder, record["spec"]))
            else:
                folder = "handoff/" + args.label
                path = ANALYSIS / folder / split / f"{source}_{size}_{steps}.json"
                record = json.loads(path.read_text())
                if (
                    record["files"] != expected
                    or record["runtime"] != COMMIT
                    or record["count"] != 1000
                    or record["dataset"] != split
                    or record["schedule"] != f"{source}:{size}:{steps}"
                ):
                    raise ValueError(path)
            target = ANALYSIS / "paired_public" / folder / split
            target.mkdir(exist_ok=True, parents=True)
            samples.append(influence(path, real, record, target))
            cells[steps] = {name: record[name] for name in ("patch_fid", "psnr", "alex_lpips")}
        effects = {
            "prefix": contrast(samples, [-1, 0, 1, 0]),
            "last": contrast(samples, [-1, 1, 0, 0]),
            "last_recursive_input": contrast(samples, [0, 0, -1, 1]),
            "combined": contrast(samples, [-1, 0, 0, 1]),
            "interaction": contrast(samples, [1, -1, -1, 1]),
        }
        output.append(
            dict(
                source=source,
                size=int(size),
                factor=int(factor),
                dataset=split,
                paths=cells,
                effects=effects,
            )
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True, help="source:size:factor")
    parser.add_argument(
        "--release", type=Path, default=EXPORTS_DIRECTORY / "Steppe-AyVAE-Recursive"
    )
    parser.add_argument("--label", default="final")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    comparisons = table(args)
    if args.output:
        args.output.write_text(json.dumps(comparisons, allow_nan=False, indent=2) + "\n")
    print(
        "| Input | M | Scale | Stock | Last changed | Prefix changed | All changed | Δ prefix | Δ last | Interaction | Δ total |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in comparisons:
        values = [f"{s['patch_fid']:.4f}" for s in row["paths"].values()]
        for key in ("prefix", "last", "interaction", "combined"):
            effect = row["effects"][key]
            values.append(f"{effect['patch_fid']:+.3f} ± {effect['local_se']:.3f}")
        print(
            f"| {row['source']} | {row['size']} | {row['factor']}× | " + " | ".join(values) + " |"
        )


if __name__ == "__main__":
    main()
