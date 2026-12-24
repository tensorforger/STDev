"""Describe tails and category variation in the locked full-set reconstruction checks."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from paired import DATASETS, ROOT
from stratify import distances
from verify_release import read, replays, unique

STUDY = RESEARCH_DIRECTORY / "ar12_taiga" / "outcomes.json"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "taiga_outcomes.md"
GROUPS = {
    "Animals_Photo": "Animals",
    "Architecture_&_Interiors Photo": "Architecture and interiors",
    "Cinematic_Photo": "Cinematic",
    "Human_Photo": "Human",
    "Nature_&_Macro Texture": "Nature and macro",
    "Night_&_Neon Photo": "Night and neon",
    "Robotics_Photo": "Robotics",
    "Vehicles_Photo": "Vehicles",
}
SOURCES = {"h3": "H3", "flux": "FLUX.2"}
EFFORTS = ("high", "medium", "low")


def scores(folder: Path, name: str, fidelity: bool) -> dict[str, np.ndarray]:
    """Load compact per-image measures only, in manifest order and at the recorded seed."""
    with safe_open(folder / (name + ".safetensors"), framework="np") as file:
        values = {
            k: file.get_tensor(k)
            for k in ("psnr", "alex_lpips", "color_shift_32")
            if k in file.keys()
        }
    if fidelity:
        values.update(distances(folder, name, values))
    if not all(x.shape == (1000,) and np.isfinite(x).all() for x in values.values()):
        raise ValueError(name)
    return values


def summary(changes: np.ndarray, lpips: np.ndarray, color: np.ndarray) -> dict:
    """Summarize paired PSNR differences [seeds,N] and seed-917 LPIPS and color differences [N]."""
    if changes.ndim != 2 or lpips.shape != changes[0].shape or color.shape != lpips.shape:
        raise ValueError("Mismatched image order")
    values = changes[0]
    return dict(
        count=len(values),
        mean=float(values.mean()),
        median=float(np.median(values)),
        lower=float(np.quantile(values, 0.05)),
        minimum=float(values.min()),
        wins=int((values > 0).sum()),
        severe=int((values < -1).sum()),
        persistent=int(np.all(changes < -1, axis=0).sum()),
        improve_all=int(np.all(changes > 0, axis=0).sum()),
        lpips=float(lpips.mean()),
        lpips_wins=int((lpips < 0).sum()),
        lpips_upper=float(np.quantile(lpips, 0.95)),
        color=float(color.mean()),
        color_wins=int((color < 0).sum()),
        both=int(((lpips < 0) & (values > 0)).sum()),
        neither=int(((lpips > 0) & (values < 0)).sum()),
    )


def examine(weight: dict, split: str, checks: list[dict], manifest: list[str] | None) -> dict:
    """Compare the same candidate hashes and eager native scores as the package verifier."""
    folder = ROOT / DATASETS[split]
    baseline = scores(folder, checks[0]["first"], True)
    first = scores(folder, checks[0]["second"], True)
    draws = [first] + [scores(folder, r["second"], False) for r in checks[1:]]
    delta = np.stack([r["psnr"] - baseline["psnr"] for r in draws])
    lpips = first["alex_lpips"] - baseline["alex_lpips"]
    color = first["color_shift_32"] - baseline["color_shift_32"]
    for decoded, record in zip(delta, checks, strict=True):
        if not math.isclose(float(decoded.mean()), record["psnr_difference"], abs_tol=1e-6):
            raise ValueError("Different PSNR arrays")
    all_images = summary(delta, lpips, color)
    observed = checks[0]["strata"][0]["fidelity"]
    for field, metric in (("lpips", "alex_lpips"), ("color", "color_shift_32")):
        if not math.isclose(all_images[field], observed[metric]["delta"], abs_tol=1e-7):
            raise ValueError("Different image distances")
    groups = {}
    if manifest is not None:
        categories = np.asarray([GROUPS[p.split("/")[0]] for p in manifest])
        for label in GROUPS.values():
            mask = categories == label
            groups[label] = summary(delta[:, mask], lpips[mask], color[mask])
        for key in (
            "count",
            "wins",
            "severe",
            "persistent",
            "lpips_wins",
            "color_wins",
            "both",
            "neither",
        ):
            assert sum(t[key] for t in groups.values()) == all_images[key]
    cases = []
    for metric, values in (("psnr", delta.mean(0)), ("lpips", -lpips), ("color", -color)):
        for rank, i in enumerate(np.argsort(values, kind="stable")[:5]):
            cases.append(
                dict(
                    metric=metric,
                    rank=rank + 1,
                    index=int(i),
                    name=manifest[i] if manifest else f"{i:04d}",
                    db=delta[:, i].tolist(),
                    lpips=float(lpips[i]),
                    color=float(color[i]),
                )
            )
    return dict(
        source=weight["source"],
        effort=weight["effort"],
        run=weight["run"],
        sha256=weight["sha256"],
        dataset=split,
        reference=checks[0]["first"],
        draws=[r["second"] for r in checks],
        all_images=all_images,
        groups=groups,
        cases=cases,
    )


def collect() -> list[dict]:
    """Require the complete selected set, one ordered input list and all paired results."""
    metadata = json.loads(
        (BENCHMARK_DATA_DIRECTORY / DATASETS["axis"] / "manifest.json").read_bytes()
    )
    manifest = metadata["source_paths"]
    if metadata["sample_names"] != [f"{i:04d}" for i in range(1000)] or len(set(manifest)) != 1000:
        raise ValueError("The Axis manifest changed")
    selection = read("status")["selections"]
    items = read("artifacts")
    results = read("results")
    checks = read("paired")
    records = []
    for source in SOURCES:
        for effort in EFFORTS:
            weight = unique(items, kind="decoder", source=source, effort=effort)
            original = unique(results, key=selection[source][effort], source=source)
            for split, dataset in DATASETS.items():
                pairs = replays(checks, weight, dataset, original)
                records.append(examine(weight, split, pairs, manifest if split == "axis" else None))
    return records


def render(records: list[dict]) -> str:
    """Report conditional changes per image without attributing an FID to a single sample."""
    lines = [
        "# Taiga · Where reconstruction improves",
        "",
        "Compare with the original eager native decoder on 1,000 Axis v1 1k images and "
        "1,000 reserved 4KLSDB photos. Each uses 1024² native posterior means, BF16 and no HFF. "
        "Use the selected graphs. H3 High is 0188 EMA at two calls, shift 2/3, correction 0.66, "
        "noise 1. Medium is 0194 raw at one call and noise 1, Low is direct 0192 EMA. "
        "FLUX.2 High 0189 and Medium 0191 use raw weights, three calls at shift 5/6 with "
        "correction 0.4 and 0.55 and noise 0.75 and 0.3 respectively. Low is direct 0193 raw.",
        "",
        "Changes subtract stock. Use seed 917 except for the repeated losses in the last column. "
        "Count wins strictly. Both means higher PSNR and lower AlexNet LPIPS on the same image. "
        "A repeated loss means PSNR more than 1 dB below stock on each of the three draws "
        "917, 6129 and 9337. Low is deterministic. The tail columns are empirical percentiles. "
        "A reduction in average patch FID need not improve every particular image.",
        "",
        "| Model | Set | Mean Δ dB | Median | 5th percentile | Higher PSNR | Lower LPIPS | Both | Lose >1 dB | Repeated |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        stats = record["all_images"]
        split = "Axis" if record["dataset"] == "axis" else "Reserved"
        repeat = str(stats["persistent"]) if len(record["draws"]) > 1 else "—"
        lines.append(
            f"| {SOURCES[record['source']]} {record['effort'].title()} | {split} | "
            f"{stats['mean']:+.3f} | {stats['median']:+.3f} | {stats['lower']:+.3f} | {stats['wins']} | "
            f"{stats['lpips_wins']} | {stats['both']} | {stats['severe']} | {repeat} |"
        )
    lines += [
        "",
        "## Axis categories",
        "",
        "Each entry gives the mean PSNR change in dB and mean LPIPS change ×1,000. "
        "Positive dB and negative LPIPS favor Taiga. Categories come from the original image folders. "
        "No subgroup FID was used for model selection.",
        "",
    ]
    for source in SOURCES:
        models = [unique(records, source=source, effort=e, dataset="axis") for e in EFFORTS]
        lines += [
            "### " + SOURCES[source],
            "",
            "| Category | Images | High | Medium | Low |",
            "|---|---:|---:|---:|---:|",
        ]
        for group in GROUPS.values():
            rows = [m["groups"][group] for m in models]
            cells = " | ".join(f"{r['mean']:+.3f} / {1000 * r['lpips']:+.2f}" for r in rows)
            lines.append(f"| {group} | {rows[0]['count']} | {cells} |")
        lines.append("")
    return "\n".join(lines)


def saved() -> list[dict]:
    """Recover the selected study from the repository without external image caches."""
    records = read("outcomes")
    artifacts = read("artifacts")
    if len(records) != len(DATASETS) * len(SOURCES) * len(EFFORTS):
        raise ValueError("Incomplete study")
    for source in SOURCES:
        for effort in EFFORTS:
            decoder = unique(artifacts, source=source, effort=effort, kind="decoder")
            for split in DATASETS:
                item = unique(records, source=source, effort=effort, dataset=split)
                if (
                    item["run"] != decoder["run"]
                    or item["sha256"] != decoder["sha256"]
                    or item["all_images"]["count"] != 1000
                ):
                    raise ValueError(f"Unexpected study for {source} {effort} {split}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--saved",
        action="store_true",
        help="Render recorded aggregate results without the image and per-image score caches",
    )
    args = parser.parse_args()
    records = saved() if args.saved else collect()
    text = render(records)
    print(text)
    if args.write:
        if not args.saved:
            if STUDY.exists() and json.loads(STUDY.read_bytes()) != records:
                raise ValueError("Preserve the recorded comparisons")
            STUDY.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(text)


if __name__ == "__main__":
    main()
