"""Tie automatic and manual detail tests and the non-square public replays to the export digests."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_release import locate
from manual import default_digest

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"
RUNS = RESEARCH_OUTPUTS_DIRECTORY / "ar13_recursive"
PREVIOUS = EXPORTS_DIRECTORY / "Steppe-AyVAE-Recursive-R19"
FINAL = EXPORTS_DIRECTORY / "Steppe-AyVAE-Recursive"
REFERENCE = ROOT / "release_control"
LEVELS = [(-1.0, 1.0), (0.25, 1.0), (0.55, 1.0), (0.8, 1.0), (0.9, 1.0), (0.9, 1.6)]


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def default_path(directory: Path, before: dict, after: dict, size: int) -> list[dict]:
    """Verify the default inference parameters, both aggregate FIDs and all per-image arrays."""
    record = after["manual_detail"]
    if record["parent"] != before["run"] or record["parent_sha256"] != before["source_sha256"]:
        raise ValueError(("Calibration parent mismatch", after["run"]))
    for path, spec in ((PREVIOUS, before), (directory, after)):
        with safe_open(locate(path, spec), framework="pt") as model:
            if default_digest(model.keys(), model.get_tensor) != record["default_sha256"]:
                raise ValueError(("Default parameters changed", spec["run"]))
    tests = []
    for source, scale in (("flux2", 2), ("h3image", 4)):
        files = []
        for item in (before, after):
            number = item["run"]
            stem = f"{source}_{scale}x_t1-stock_u{size}-{number}_s917"
            files.append(RUNS / f"run_{number:04d}/benchmark" / (stem + ".json"))
        a, b = [load(file) for file in files]
        if a["count"] != 192 or b["count"] != 192 or a["dataset"] != b["dataset"]:
            raise ValueError(files)
        if dict(a["route"], upscaler=after["run"]) != b["route"]:
            raise ValueError(files)
        metrics = ("patch_fid", "fid", "psnr", "alex_lpips")
        if any(a[k] != b[k] for k in metrics):
            raise ValueError(("Aggregate changed", files))
        with (
            safe_open(files[0].with_suffix(".safetensors"), framework="np") as first,
            safe_open(files[1].with_suffix(".safetensors"), framework="np") as second,
        ):
            arrays = first.keys()
            if arrays != second.keys() or not {"psnr", "alex_lpips"} <= set(arrays):
                raise ValueError(files)
            for key in arrays:
                x, y = first.get_tensor(key), second.get_tensor(key)
                if x.shape[0] != a["count"] or not np.array_equal(x, y):
                    raise ValueError((files, key))
        tests.append(
            dict(
                source=source,
                scale=scale,
                count=a["count"],
                arrays=len(arrays),
                **{key: a[key] for key in metrics},
            )
        )
    return tests


def verify_files(row: dict, reference: dict, source: str, calls: int, upscaler: dict) -> None:
    files = {"upscaler": upscaler["sha256"]}
    if source != "ay":
        files["translator"] = reference["models"][f"{source}_{calls}"]["sha256"]
    if row["files"] != files or row["runtime"] != reference["runtime"]:
        raise ValueError((row["files"], files))


def controls(reference: dict, after: dict, size: int, label: str) -> list[dict]:
    """Compare the upward response, its range and the level error on the same 32 images."""
    cases = []
    base = ROOT / "controls"
    for scale in (2, 4):
        for source in ("ay", "h3image", "flux2"):
            key = f"{source}_{size}_{scale}"
            a = load(base / "reference/32" / f"{key}_control.json")
            b = load(base / label / "32" / f"{key}_upscaler.json")
            verify_files(a, reference, source, 1, reference["models"][f"ay_{size}"])
            verify_files(b, reference, source, 1, after)
            if a["indices"] != b["indices"] or len(set(a["indices"])) != 32:
                raise ValueError((key, "Different inputs"))
            for record, role in ((a, "control"), (b, "upscaler")):
                if record["case"] != f"{source}:{size}:{scale}:{role}":
                    raise ValueError((key, record["case"]))
                levels = [(s["hff"], s["guidance"]) for s in record["settings"]]
                if levels != LEVELS or not all(
                    math.isfinite(v) for s in record["settings"] for v in s.values()
                ):
                    raise ValueError((key, levels))
            error = statistics.mean(
                abs(u["estimated"] - v["estimated"])
                for u, v in zip(a["settings"][1:5], b["settings"][1:5], strict=True)
            )
            cases.append(
                dict(
                    source=source,
                    scale=scale,
                    count=len(b["indices"]),
                    stock=a["mean_response"],
                    actual=b["mean_response"],
                    fraction=b["mean_response"] / a["mean_response"],
                    monotone=b["monotonic_fraction"],
                    error=error,
                    guidance=b["guidance_response"],
                )
            )
    return cases


def integration(reference: dict, after: dict, size: int) -> dict:
    """Require all 22 translator routes and the direct Ay path across full and tiled decodes."""
    base = ROOT / "integration"
    samples = []
    sources = [k.rsplit("_", 1) for k in reference["models"] if not k.startswith("ay_")]
    if len(sources) != 22:
        raise ValueError(sources)
    for source, calls in [*sources, ("ay", "1")]:
        key = f"{source}_{calls}_{size}"
        a = load(base / "reference" / f"{key}_control.json")
        b = load(base / "final" / f"{key}_upscaler.json")
        verify_files(a, reference, source, int(calls), reference["models"][f"ay_{size}"])
        verify_files(b, reference, source, int(calls), after)
        for row, kind in ((a, "control"), (b, "upscaler")):
            if (row["source"], row["calls"], row["size"], row["kind"]) != (
                source,
                int(calls),
                size,
                kind,
            ):
                raise ValueError((key, kind))
            if row["ayvae"] != reference["ayvae_sha256"] or set(row["effects"]) != {
                "high",
                "medium",
                "low",
            }:
                raise ValueError((key, "Decoder mismatch"))
            if any(
                not math.isfinite(v) for sample in row["effects"].values() for v in sample.values()
            ):
                raise ValueError(key)
        if (a["inputs"], a["dimensions"]) != (b["inputs"], b["dimensions"]):
            raise ValueError((key, "Non-square test mismatch"))
        samples.append((source, a["effects"], b["effects"]))
    stats = {}
    for i, name in ((1, "stock"), (2, "recursive")):
        rows = [v for item in samples for v in item[i].values()]
        stats[name] = dict(
            mean_rgb_mae=statistics.mean(v["rgb_mae"] for v in rows),
            max_rgb_mae=max(v["rgb_mae"] for v in rows),
            max_alpha_mae=max(v["alpha_mae"] for v in rows),
            max_rgb_error=max(v["rgb_max"] for v in rows),
            min_alpha_std=min(
                item[i]["high"]["alpha_std"] for item in samples if item[0] in ("qwen", "ming")
            ),
        )
    return dict(routes=len(samples), pairs=len(samples) * 3, **stats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=FINAL)
    parser.add_argument("--sizes", nargs="+", type=int, default=[500, 100, 20])
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["default", "controls", "integration"],
        choices=["default", "controls", "integration"],
    )
    parser.add_argument(
        "--control-label", help="Default is manual followed by the calibration run number"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stock, package = [load(path / "manifest.json") for path in (REFERENCE, args.release)]
    if any(stock[k] != package[k] for k in ("runtime", "ayvae_sha256")):
        raise ValueError("Unexpected runtime or AyVAE")
    summary = {}
    for size in args.sizes:
        key = f"ay_{size}"
        after = package["models"][key]
        row = dict(size=size, run=after["run"], sha256=after["sha256"])
        if "default" in args.parts:
            parent = load(PREVIOUS / "manifest.json")["models"][key]
            row["default"] = default_path(args.release, parent, after, size)
        if "controls" in args.parts:
            label = args.control_label or f"manual{after['run']}"
            row["controls"] = controls(stock, after, size, label)
        if "integration" in args.parts:
            row["integration"] = integration(stock, after, size)
        summary[key] = row
        print(key, after["run"], "verified", *args.parts, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
