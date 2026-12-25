"""Inspect texture transfer and individual regressions without recomputing any benchmark scores."""

import argparse
import hashlib
import json
import shlex
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from safetensors import safe_open

from stdev.paths import BENCHMARK_DATA_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table import ANALYSIS, route_key

PIXEL_PAIRS = 2 * 1024 * 1023


@lru_cache(maxsize=6)
def frequencies(dataset: str, factor: int) -> np.ndarray:
    """Raw Immerkaer values at the actual reference or input resolution, in levels out of 255."""
    import torch

    from stdev.hff.immerkaer import compute_raw_immerkaer

    if dataset not in {"axis_v1_1k_recursive", "taiga_holdout_4klsdb_1k"} or factor not in (
        1,
        2,
        4,
    ):
        raise ValueError((dataset, factor))
    root = BENCHMARK_DATA_DIRECTORY / dataset
    size = 1024 // factor
    source = root / ("rgb.npy" if factor == 1 else f"rgb_{size}.npy")
    target = ANALYSIS / "texture_profiles" / dataset / f"{size}.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    array = np.load(source, mmap_mode="r")
    if array.shape != (1000, size, size, 3) or array.dtype != np.uint8:
        raise ValueError(source)
    if target.exists():
        result = json.loads(target.read_text())
        if (
            result["input"] != source.name
            or result["bytes"] != source.stat().st_size
            or result["sha256"] != hashlib.sha256(array).hexdigest()
        ):
            raise ValueError(target)
    else:
        values = []
        fingerprint = hashlib.sha256()
        for index in range(0, 1000, 4):
            batch = array[index : index + 4]
            fingerprint.update(batch)
            image = torch.tensor(batch).movedim(-1, 1).float() / 255.0
            values.extend((compute_raw_immerkaer(image) * 255.0).tolist())
        result = dict(
            input=source.name,
            bytes=source.stat().st_size,
            sha256=fingerprint.hexdigest(),
            values=values,
        )
        target.write_text(json.dumps(result, allow_nan=False) + "\n")
    data = np.asarray(result["values"])
    if data.shape != (1000,) or not np.isfinite(data).all():
        raise ValueError(target)
    return data


def load(path: Path) -> dict:
    with safe_open(path.with_suffix(".safetensors"), framework="numpy") as f:
        details = {
            k: f.get_tensor(k).astype(np.float64)
            for k in ("boundary_gradient", "psnr", "alex_lpips", "color_shift_32")
        }
    edge = details.pop("boundary_gradient")[:, :, 0] / PIXEL_PAIRS
    return dict(**details, output=edge[:, 0], target=edge[:, 1])


def pooled(paths: list[Path]) -> dict:
    """Average within each image after checking that every source shares the same target."""
    records = [load(path) for path in paths]
    for row in records[1:]:
        np.testing.assert_allclose(records[0]["target"], row["target"], atol=1e-5)
    return {key: np.mean([item[key] for item in records], axis=0) for key in records[0]}


def compare(stock: list[Path], test: list[Path], threshold: float, frequency: bool = False) -> dict:
    """Use ground truth gradients for the deciles and a paired LPIPS threshold for the adverse tail."""
    a, b = pooled(stock), pooled(test)
    truth = a["target"]
    np.testing.assert_allclose(truth, b["target"], atol=1e-5)
    if len(truth) != 1000 or not all(
        np.isfinite(v).all() for entry in (a, b) for v in entry.values()
    ):
        raise ValueError(test)
    order = truth.argsort(kind="stable")
    diff = b["alex_lpips"] - a["alex_lpips"]
    adverse = diff.argsort()[::-1]
    adverse = adverse[diff[adverse] > threshold]
    groups = dict(
        all=order,
        smooth=order[:100],
        middle=order[100:-100],
        textured=order[-100:],
        adverse=adverse,
    )
    if frequency:
        info = json.loads(test[0].read_text())
        factor = info["route"]["factor"]
        if info["route"]["variant"]:
            raise ValueError("Frequency breakdown requires the original RGB input")
        high, low = [frequencies(info["dataset"], size) for size in (1, factor)]
        rank = ((high + 0.1) / (low + 0.1)).argsort(kind="stable")
        groups.update(low_ratio=rank[:100], middle_ratio=rank[100:-100], high_ratio=rank[-100:])
    summary = {}
    for label, idx in groups.items():
        if not len(idx):
            continue
        scores = dict(
            count=len(idx),
            above=int(np.sum(diff[idx] > threshold)),
            mean_target_gradient=float(truth[idx].mean()),
            relative_gradient={
                k: float(row["output"][idx].sum() / truth[idx].sum())
                for k, row in (("stock", a), ("candidate", b))
            },
            **{
                key: float((b[key][idx] - a[key][idx]).mean())
                for key in ("psnr", "alex_lpips", "color_shift_32")
            },
        )
        summary[label] = scores
    return dict(groups=summary, indices=adverse.tolist(), limit=threshold)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument(
        "--frequency",
        action="store_true",
        help="Also group by the raw target to input Immerkaer ratio",
    )
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument(
        "--examples", action="store_true", help="Print shell commands to replay the adverse tail"
    )
    parser.add_argument(
        "--pool-sources",
        action="store_true",
        help="Average aligned images across one group of sources",
    )
    parser.add_argument("--limit", type=int, help="Maximum number of adverse examples to replay")
    args = parser.parse_args()
    if args.limit is not None and (not args.examples or args.limit <= 0):
        parser.error("A positive limit is valid only with --examples")
    if args.threshold < 0:
        raise ValueError(args.threshold)
    originals = {}
    for file in sorted((ANALYSIS / "references").glob("*/1000/*.json")):
        if file.name == "metrics.json":
            continue
        row = json.loads(file.read_text())
        if row["route"]["translator"] is None and row["route"]["upscaler"] is None:
            originals[route_key(row)] = file
    if not args.examples:
        print(
            "| Path | Group | n | LPIPS tail | Target gradient | Stock / real | New / real | Δ dB | Δ LPIPS | Δ color |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    batches = [args.paths] if args.pool_sources else [[p] for p in args.paths]
    for paths in batches:
        records = [json.loads(p.read_text()) for p in paths]
        keys = []
        sources = []
        for item in records:
            route = item["route"].copy()
            sources.append(route.pop("source"))
            keys.append((item["dataset"], item["count"], route))
        if any(k != keys[0] for k in keys) or len(set(sources)) != len(sources):
            raise ValueError("Vary only the input source in a pooled comparison")
        controls = [originals[route_key(record)] for record in records]
        title = paths[0].stem.replace(sources[0], "+".join(sources), 1)
        report = compare(controls, paths, args.threshold, args.frequency)
        if args.examples:
            if indices := report["indices"][: args.limit]:
                print(
                    shlex.join(
                        [
                            "python",
                            "-I",
                            "scripts/analysis/ar13_recursive/examples.py",
                            *map(str, controls),
                            *map(str, paths),
                            "--indices",
                            *map(str, indices),
                        ]
                    )
                )
            continue
        for i, (label, group) in enumerate(report["groups"].items()):
            ratio = group["relative_gradient"]
            print(
                f"| {title if i == 0 else ''} | {label} | {group['count']} | {group['above']} | "
                f"{group['mean_target_gradient']:.3f} | {ratio['stock']:.3f} | {ratio['candidate']:.3f} | "
                f"{group['psnr']:+.3f} | {group['alex_lpips']:+.5f} | {group['color_shift_32']:+.4f} |"
            )


if __name__ == "__main__":
    main()
