"""Match generated latents across the release and recursive upscalers at fixed translator and noise."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import COMMIT

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"
RELEASE = EXPORTS_DIRECTORY / "Steppe-AyVAE-Recursive"


def metric(records: dict[str, tuple[dict, dict]], name: str) -> dict:
    """Per-image differences. Exclude a missing measurement only when both paths lack it."""
    scenes = []
    values = []
    for scene, (stock, trial) in records.items():
        a, b = stock[name], trial[name]
        if (a is None) != (b is None):
            raise ValueError((scene, name))
        if a is not None:
            values.append((a, b))
            scenes.append(scene)
    if not values:
        raise ValueError(name)
    inputs = np.asarray(values, dtype=np.float64)
    if not np.isfinite(inputs).all():
        raise ValueError(name)
    before, after = inputs.T
    delta = after - before
    return dict(
        count=len(values),
        stock=float(np.median(before)),
        recursive=float(np.median(after)),
        stock_p90=float(np.quantile(before, 0.9)),
        recursive_p90=float(np.quantile(after, 0.9)),
        mean_difference=float(np.mean(delta)),
        median_difference=float(np.median(delta)),
        lower=int((delta < 0).sum()),
        highest_increase=scenes[int(delta.argmax())],
        largest_delta=float(delta.max()),
        highest_decrease=scenes[int(delta.argmin())],
        smallest_delta=float(delta.min()),
    )


def expected_scenes(source: str, scale: int, limit: int) -> dict[str, int]:
    """Use the original generation order and the same maximum output size as generated.py."""
    base = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/generated"
    name = {"flux2": "flux", "h3image": "h3"}[source]
    latents = sorted((base / name / "latents").glob("*.safetensors"))
    if len(latents) != 40:
        raise ValueError((source, len(latents)))
    selected = {}
    for index, path in enumerate(latents):
        metadata = base / "selected" / name / path.stem / "review.json"
        trial = json.loads(metadata.read_text())["settings"]["trial"]
        if max(trial["width"], trial["height"]) * scale <= limit:
            selected[path.stem] = index
    if not selected:
        raise ValueError((source, scale, limit))
    return selected


def compare(spec: str, args: argparse.Namespace) -> dict:
    source, size, scale = spec.split(":")
    released = json.loads((ROOT / "release_control/manifest.json").read_text())
    trial = json.loads((args.release / "manifest.json").read_text())
    if (
        released["runtime"] != COMMIT
        or trial["runtime"] != COMMIT
        or released["ayvae_sha256"] != trial["ayvae_sha256"]
    ):
        raise ValueError("Incorrect runtime or AyVAE")
    directory = ROOT / "generated" / source / f"{scale}x"
    label = f"upscaler_1_{size}_{args.label}"
    stock = f"control_1_{size}"
    hashes = {
        "translator": released["models"][f"{source}_1"]["sha256"],
        "upscaler": released["models"][f"ay_{size}"]["sha256"],
    }
    candidate = dict(hashes, upscaler=trial["models"][f"ay_{size}"]["sha256"])
    records = {}
    dimensions = {}
    peaks = []
    seeds = {}
    for path in sorted(directory.glob(f"*/{label}/scores.json")):
        folder = path.parent.parent
        original = json.loads((folder / stock / "scores.json").read_text())
        revised = json.loads(path.read_text())
        inputs = original["identity"]
        if (
            inputs["source"],
            inputs["scale"],
            inputs["size"],
            inputs["calls"],
            inputs["model"],
            inputs["files"],
            inputs["name"],
            inputs["kind"],
            inputs["revision"],
        ) != (source, int(scale), int(size), 1, stock, hashes, folder.name, "control", COMMIT):
            raise ValueError(path)
        if revised["identity"] != dict(inputs, kind="upscaler", model=label, files=candidate):
            raise ValueError((path, "Changed inputs or files"))
        if original["generation"] != revised["generation"] or original["crops"] != revised["crops"]:
            raise ValueError((path, "Mismatched native generation or inspection regions"))
        if original["scores"]["flat_fraction"] != revised["scores"]["flat_fraction"]:
            raise ValueError((path, "Mismatched flat region"))
        seeds[folder.name] = inputs["seed"]
        records[folder.name] = original["scores"], revised["scores"]
        peaks.append(revised["peak_gib"])
        shape = [revised["generation"][axis] * int(scale) for axis in ("width", "height")]
        dimensions[folder.name] = shape
    if seeds != expected_scenes(source, int(scale), args.limit):
        raise ValueError((label, source, len(records), seeds))
    metrics = {
        key: metric(records, key)
        for key in ("rms", "low_rms", "chroma_99", "flat_activity", "clipped", "gradient_rms")
    }
    return dict(
        source=source,
        size=int(size),
        factor=int(scale),
        model=label,
        peak_gib=max(peaks),
        count=len(records),
        max_side=max(max(shape) for shape in dimensions.values()),
        metrics=metrics,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", help="source:size:scale")
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--label", default="final")
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    specs = args.cases or [
        f"{source}:{size}:{factor}"
        for source in ("h3image", "flux2")
        for size in (500, 100, 20)
        for factor in (2, 4)
    ]
    rows = [compare(case, args) for case in specs]
    print(
        "| Source | M | Scale | N | Drift | p90 | Lower drift | Chroma | Flat activity | Clipped | Peak GiB |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        scores = row["metrics"]

        def pair(key: str, suffix: str = "", fmt: str = ".2f") -> str:
            return " → ".join(format(scores[key][k + suffix], fmt) for k in ("stock", "recursive"))

        cells = [
            row["source"],
            str(row["size"]),
            str(row["factor"]) + "×",
            str(row["count"]),
            pair("low_rms"),
            pair("low_rms", "_p90"),
            str(scores["low_rms"]["lower"]),
            pair("chroma_99"),
            pair("flat_activity"),
            pair("clipped", fmt=".2%"),
            f"{row['peak_gib']:.2f}",
        ]
        print("| " + " | ".join(cells) + " |")
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
