"""Paired image sensitivity against the legacy or current public Steppe node path."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from safetensors import safe_open
from safetensors.numpy import load_file

from stdev.paths import EXPORTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import REAL, SPLITS, Distribution, difference, influence
from public_panel import ANALYSIS, AXIS, HOLDOUT, Case, results


def available(path: Path) -> bool:
    if not path.exists():
        return False
    with safe_open(path, framework="np") as f:
        return "features" in f.keys()


def find(folder: str, row: dict) -> Path | None:
    """Additional renders can supply missing features only with identical settings, files and scores."""
    key = row["spec"].replace(":", "_")
    for label in (folder, "checks/" + folder):
        path = ANALYSIS / label / row["dataset"] / f"{key}.json"
        if not available(path.with_suffix(".safetensors")):
            continue
        actual = json.loads(path.read_text())
        if any(actual[k] != row[k] for k in ("dataset", "count", "spec", "runtime", "files")):
            raise ValueError(path)
        if any(abs(actual[k] - row[k]) > 0.001 for k in ("psnr", "alex_lpips", "patch_fid")):
            raise ValueError((path, "Repeat drift"))
        return path
    return None


def compare(args: argparse.Namespace) -> tuple[list[dict], set[str]]:
    split = HOLDOUT if args.holdout else AXIS
    base = json.loads((ANALYSIS / "release_control" / "manifest.json").read_text())["models"]
    trial = json.loads((args.release / "manifest.json").read_text())["models"]
    stock = results("deployment", split, base, trial)
    new = results(args.folder, split, base, trial)
    selected = (
        [Case.parse(s) for s in args.cases]
        if args.cases
        else [key for key in new if key.kind in ("candidate", "upscaler") and key.factor > 1]
    )
    if not selected:
        raise ValueError("No public candidates")
    pairs = []
    missing = set()
    for candidate in sorted(selected):
        control = candidate.native() if args.native else replace(candidate, kind="control")
        pair = []
        for folder, current, catalog in (
            ("deployment", control, stock),
            (args.folder, candidate, new),
        ):
            row = catalog.get(current)
            if row is None or (path := find(folder, row)) is None:
                missing.add(folder + " " + current.spelling())
                continue
            pair.append((folder, path, row))
        if len(pair) == 2:
            pairs.append(pair)
    if args.missing or missing:
        return [], missing
    real = Distribution.from_samples(
        load_file(REAL / SPLITS[split] / "real.safetensors")["features"]
    )
    output = []
    cache = {}
    for items in pairs:
        grouped = []
        for label, path, row in items:
            target = ANALYSIS / "paired_public" / label / split
            target.mkdir(exist_ok=True, parents=True)
            if path not in cache:
                cache[path] = influence(path, real, row, target)
            grouped.append(cache[path])
        control, trial = [entry[2] for entry in items]
        output.append(
            dict(
                source=trial["spec"],
                reference=control["spec"],
                runs=trial["runs"],
                dataset=split,
                baseline=control["patch_fid"],
                result=trial["patch_fid"],
                time_ratio=trial["latency_ms"] / control["latency_ms"],
                **difference(*grouped),
            )
        )
    return output, missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="final")
    parser.add_argument(
        "--release", type=Path, default=EXPORTS_DIRECTORY / "Steppe-AyVAE-Recursive"
    )
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--missing", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    entries, missing = compare(args)
    if args.missing:
        if missing:
            print(*sorted(missing), sep="\n")
        return
    if missing:
        raise ValueError(sorted(missing))
    print(
        "| Public | T/U | Base | New | Δ patch FID ± SE | Δ PSNR | Δ LPIPS | LPIPS wins | Time ratio |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in entries:
        print(
            f"| {item['source']} | {item['runs']} | {item['baseline']:.4f} | {item['result']:.4f} | "
            f"{item['patch_fid_delta']:+.4f} ± {item['patch_fid_local_se']:.4f} | "
            f"{item['psnr_delta']:+.3f} | {item['alex_lpips_delta']:+.5f} | "
            f"{100 * item['alex_lpips_improved_fraction']:.1f}% | {item['time_ratio']:.2f}× |"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(entries, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
