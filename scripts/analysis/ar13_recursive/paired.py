"""Paired sensitivity to benchmark composition for the full chains with saved Inception features."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT

sys.path.insert(0, str(Path(__file__).parent))
from table import ANALYSIS, route_key

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/analysis/ar11_ayvae"))
from paired_fid import Distribution, score

REAL = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/confirmation"
SPLITS = {
    "axis_v1_1k_recursive": "axis_v1_1k_taiga",
    "taiga_holdout_4klsdb_1k": "taiga_holdout_4klsdb_1k",
}


def influence(original: Path, real: Distribution, expected: dict, folder: Path) -> dict:
    """Check the final score and cache image influence for a single fixed model."""
    dest = folder / (original.stem + ".safetensors")
    if dest.exists():
        items = load_file(dest)
        if abs(items["patch_fid"].item() - expected["patch_fid"]) >= 1e-3:
            raise ValueError(f"Inconsistent score for {original}")
        return items
    values = load_file(original.with_suffix(".safetensors"))
    if "features" not in values:
        raise ValueError(f"{original} requires an evaluation with --features")
    result, impacts = score(real, Distribution.from_samples(values["features"]))
    if abs(result - expected["patch_fid"]) >= 1e-3:
        raise ValueError((original, result, expected["patch_fid"]))
    items = {"influence": impacts, "patch_fid": np.asarray([result])}
    for key in ("psnr", "alex_lpips"):
        array = values[key].astype(np.float64)
        if array.shape != (1000,) or abs(array.mean() - expected[key]) > 1e-4:
            raise ValueError((original, key))
        items[key] = array
    pending = dest.with_suffix(f".{os.getpid()}.partial")
    save_file(items, pending)
    pending.replace(dest)
    return items


def difference(a: dict, b: dict) -> dict:
    """Keep the two endpoints paired by image, including the 16 correlated patches per image."""
    result = dict(patch_fid_delta=(b["patch_fid"] - a["patch_fid"]).item())
    for key in ("influence", "psnr", "alex_lpips"):
        values = b[key] - a[key]
        metric = "patch_fid" if key == "influence" else key
        result[metric + "_local_se"] = values.std(ddof=1).item() / math.sqrt(len(values))
        if key != "influence":
            result[metric + "_delta"] = values.mean().item()
            result[metric + "_improved_fraction"] = float(
                np.mean(values > 0 if key == "psnr" else values < 0)
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--base", default="references")
    args = parser.parse_args()
    paths = [path for path in args.results if path.name != "metrics.json"]
    split = json.loads(paths[0].read_text())["dataset"]
    truth = load_file(REAL / SPLITS[split] / "real.safetensors")
    real = Distribution.from_samples(truth["features"])
    target = ANALYSIS / "paired" / split
    target.mkdir(exist_ok=True, parents=True)
    controls = {}
    for path in sorted((ANALYSIS / args.base / split / "1000").glob("*.json")):
        result = json.loads(path.read_text())
        if (
            "route" in result
            and result["route"]["translator"] is None
            and result["route"]["upscaler"] is None
        ):
            controls[route_key(result)] = (path, result)
    for path in paths:
        record = json.loads(path.read_text())
        if record["dataset"] != split or record["count"] != 1000:
            raise ValueError(path)
        base, stock = controls[route_key(record)]
        first = influence(base, real, stock, target)
        second = influence(path, real, record, target)
        paired = dict(
            dataset=split,
            count=1000,
            stock=base.stem,
            candidate=path.stem,
            **difference(first, second),
        )
        out = target / (path.stem + ".json")
        pending = out.with_suffix(f".{os.getpid()}.tmp")
        pending.write_text(json.dumps(paired, indent=2, allow_nan=False) + "\n")
        pending.replace(out)
        print(path.stem, paired["patch_fid_delta"], paired["patch_fid_local_se"], flush=True)


if __name__ == "__main__":
    main()
