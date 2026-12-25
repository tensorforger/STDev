"""Check every exported file against its own stock model, including calibration and HFF projection."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from safetensors import safe_open

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manual import PROJECTION, default_digest

REFERENCE = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive/release_control"
RELEASE = EXPORTS_DIRECTORY / "Steppe-AyVAE-Recursive"
UNCHANGED = (
    "modelspec.architecture",
    "modelspec.license",
    "steppe.format",
    "steppe.kind",
    "steppe.model_config",
    "steppe.latent_space",
    "steppe.original_sha256",
)


def locate(directory: Path, record: dict) -> Path:
    """Check the expected name, byte length and digest before loading a tensor."""
    name = record["name"]
    if Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError(name)
    path = directory / name
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError(path)
    return path


def difference(original: Path, candidate: Path, manual: dict | None = None) -> dict:
    """Check every parameter and return relative Frobenius distance in exported precision."""
    changed_projection = []
    reference_norm = 0.0
    change_norm = 0.0
    parameters = changed = calibrated = projections = 0
    with safe_open(original, framework="pt") as a, safe_open(candidate, framework="pt") as b:
        if a.keys() != b.keys():
            raise ValueError((candidate, "Tensor inventory changed"))
        for key in UNCHANGED:
            if a.metadata()[key] != b.metadata()[key]:
                raise ValueError((candidate, key))
        if manual and default_digest(b.keys(), b.get_tensor) != manual["default_sha256"]:
            raise ValueError("The null HFF path does not match the pre-calibration model")
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError((candidate, key, x.shape, y.shape, x.dtype, y.dtype))
            if key.startswith("stats."):
                if not x.equal(y):
                    raise ValueError((candidate, key, "Changed calibration"))
                calibrated += x.numel()
                continue
            if key.startswith(PROJECTION):
                if not x.equal(y):
                    changed_projection.append(key)
                projections += x.numel()
            parameters += x.numel()
            changed += int((x != y).sum().item())
            reference_norm += x.float().square().sum().item()
            change_norm += (y.float() - x.float()).square().sum().item()
    if sorted(changed_projection) != (manual or {}).get("changes", []):
        raise ValueError((candidate, "Unexpected change in HFF projection", changed_projection))
    relative = math.sqrt(change_norm / reference_norm)
    if not (math.isfinite(relative) and relative > 0 and changed and calibrated and projections):
        raise ValueError((candidate, relative, changed, calibrated, projections))
    return dict(
        parameters=parameters,
        calibrated=calibrated,
        hff_projection=projections,
        manual_detail=manual,
        changed=changed,
        relative=relative,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--release", type=Path, default=RELEASE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--partial", action="store_true")
    group.add_argument("--family", choices=("upscalers", "translators"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    base, trial = [
        json.loads((p / "manifest.json").read_text()) for p in (args.reference, args.release)
    ]
    if any(base[key] != trial[key] for key in ("runtime", "ayvae_sha256")):
        raise ValueError("Runtime or AyVAE revision mismatch")
    expected = set(base["models"])
    if args.family:
        expected = {k for k in expected if k.startswith("ay_") == (args.family == "upscalers")}
    actual = set(trial["models"])
    if (
        len(base["models"]) != 25
        or not actual
        or not actual <= expected
        or (not args.partial and actual != expected)
    ):
        raise ValueError(
            ("Unexpected release inventory", sorted(expected - actual), sorted(actual - expected))
        )
    results = {}
    for key, item in sorted(trial["models"].items()):
        src = locate(args.reference, base["models"][key])
        dst = locate(args.release, item)
        if item.get("manual_detail") and not key.startswith("ay_"):
            raise ValueError("A translator cannot use upscaler detail calibration")
        row = difference(src, dst, item.get("manual_detail"))
        results[key] = dict(
            **row, run=item["run"], original=base["models"][key]["sha256"], candidate=item["sha256"]
        )
        print(key, row["parameters"], f"{100 * row['relative']:.3f}% relative change", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("Verified", len(results), "models", flush=True)


if __name__ == "__main__":
    main()
