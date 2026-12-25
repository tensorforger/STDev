"""Follow a change in the translation or the first enlargement through a four-pass center zoom."""

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resampling import DIFFERENCE
from zoom import (
    COMMIT,
    OUTPUT,
    RELEASE,
    SIDES,
    PublicPipe,
    TranslateSettings,
    center,
    sequence,
    write,
)
from zoom_panel import AXIS_ROWS, SOURCE, scenes

ROOT = OUTPUT / "propagation"
FAMILIES = ("axis", "generated")
ORIGINS = {"translation": 1, "first": 2, "released_first": 2}


def trajectory(
    pipe: PublicPipe, code: Tensor, index: int, offset: int, first: PublicPipe | None
) -> dict[int, Tensor]:
    """CPU [1,48,128,128] Ay input to [1,3,64,64] CUDA RGB at each depth in byte levels."""
    seeds = [index + 100000 * i for i in range(4)]
    seeds[0] += offset
    views = {}
    for factor, _, output in sequence(pipe, code, seeds, 2048, first_pass=first):
        crop = center(output, 64 * factor)
        views[factor] = functional.avg_pool2d(crop, factor) * 255
    if tuple(views) != SIDES or any(v.shape != (1, 3, 64, 64) for v in views.values()):
        raise ValueError("The same field of view must be present at every step")
    return views


def response(a: dict[int, Tensor], b: dict[int, Tensor], start: int) -> dict:
    """Changes of matching [1,3,64,64] RGB views, in 0–255 levels on the input pixel grid."""
    for factor in SIDES:
        if factor < start:
            torch.testing.assert_close(a[factor], b[factor], rtol=0, atol=0)
    delta = {scale: b[scale] - a[scale] for scale in SIDES if scale >= start}
    initial = delta[start].flatten()
    power = float(initial.square().mean())
    if power <= 0:
        raise ValueError("The changed seed had no effect")
    rms = {str(scale): float(d.square().mean().sqrt()) for scale, d in delta.items()}
    end = delta[16]
    dot = float((end.flatten() * initial).mean())
    return dict(
        initial=[hashlib.sha256(v[start].cpu().numpy()).hexdigest() for v in (a, b)],
        rms=rms,
        gain=rms["16"] / rms[str(start)],
        retained=dot / power,
        bias=float(end.mean((-2, -1)).abs().mean()),
        coarse=float(functional.avg_pool2d(end, 8).square().mean().sqrt()),
    )


@torch.inference_mode()
def assess(pipe: PublicPipe, stock: PublicPipe | None, codes: Tensor, index: int) -> dict:
    """Keep CPU BCHW native codes and all later random draws identical within each comparison."""
    raw = pipe.translator.translate(codes, TranslateSettings(seed=917))
    other = pipe.translator.translate(codes, TranslateSettings(seed=917 + DIFFERENCE))
    base = trajectory(pipe, raw, index, 0, None)
    translation = response(base, trajectory(pipe, other, index, 0, None), 1)
    first = response(base, trajectory(pipe, raw, index, DIFFERENCE, None), 2)
    shared = (
        first
        if stock is None
        else response(
            trajectory(pipe, raw, index, 0, stock),
            trajectory(pipe, raw, index, DIFFERENCE, stock),
            2,
        )
    )
    return dict(translation=translation, first=first, released_first=shared)


def check(spec: str, args: argparse.Namespace) -> None:
    """Compare either one released model or one candidate with a shared released prefix."""
    source, size, variant = spec.split(":")
    if source not in SOURCE or variant not in {"control", "upscaler"}:
        raise ValueError(spec)
    pipe = PublicPipe(source, int(size), 1, 16, variant, args.release)
    stock = (
        PublicPipe(source, int(size), 1, 16, "control", args.release)
        if variant == "upscaler"
        else None
    )
    if stock is not None and (
        stock.files["translator"] != pipe.files["translator"]
        or stock.files["upscaler"] == pipe.files["upscaler"]
    ):
        raise ValueError("Expected exactly the upscaler to differ")
    identity = dict(
        source=source,
        size=int(size),
        runtime=COMMIT,
        context=2048,
        seed=917,
        increment=DIFFERENCE,
        hff=-1.0,
        guidance=1.0,
        translator=pipe.files["translator"],
        original=(stock or pipe).files["upscaler"],
    )
    folder = ROOT / ("smoke" if args.smoke else args.label) / spec.replace(":", "_")
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for key, index, codes, _, digest in scenes(source, args.smoke):
        if key.startswith("axis_") and not args.smoke and index not in AXIS_ROWS[::2]:
            continue
        path = folder / f"{key}.json"
        meta = dict(
            config=identity, student=pipe.files["upscaler"], key=key, seed=index, inputs=digest
        )
        if path.exists() and not args.smoke:
            row = json.loads(path.read_text())
            if any(row[k] != v for k, v in meta.items()):
                raise ValueError(path)
        else:
            row = dict(**meta, changes=assess(pipe, stock, codes, index))
            write(path, row)
        items.append(row)
    if len(items) != (2 if args.smoke else 32):
        raise ValueError(len(items))
    write(folder / "summary.json", items)
    print(spec, len(items), "scenes", flush=True)


def paired(spec: str, label: str) -> list[dict]:
    """Check the decoded input perturbation before comparing how two consumers propagate it."""
    source, size, kind = spec.split(":")
    if kind != "upscaler":
        raise ValueError(spec)

    def rows(subset: str, variant: str) -> list[dict]:
        path = ROOT / subset / f"{source}_{size}_{variant}" / "summary.json"
        return json.loads(path.read_text())

    baseline = rows("reference", "control")
    final = rows(label, "upscaler")
    if len(baseline) != 32 or len(set(r["key"] for r in baseline)) != 32:
        raise ValueError(spec)
    output = []
    for a, b in zip(baseline, final, strict=True):
        if any(a[k] != b[k] for k in ["config", "key", "inputs", "seed"]):
            raise ValueError("Inputs or samplers differ")
        if a["student"] != a["config"]["original"] or a["student"] == b["student"]:
            raise ValueError("Incorrect stock and candidate weights")
        for name in ("translation", "released_first"):
            if a["changes"][name]["initial"] != b["changes"][name]["initial"]:
                raise ValueError(f"{name} perturbations differ for {a['key']}")
    for group in FAMILIES:
        for origin, step in ORIGINS.items():

            def collect(samples: list[dict]) -> tuple[dict, np.ndarray]:
                values = [r["changes"][origin] for r in samples if r["key"].startswith(group + "_")]
                if len(values) != 16:
                    raise ValueError(group)
                metrics = {
                    field: float(np.median([v[field] for v in values]))
                    for field in ("gain", "retained", "bias", "coarse")
                }
                metrics["rms"] = {
                    str(k): float(np.median([v["rms"][str(k)] for v in values]))
                    for k in SIDES
                    if k >= step
                }
                return metrics, np.array([v["rms"]["16"] for v in values])

            earlier, before = collect(baseline)
            later, after = collect(final)
            output.append(
                dict(
                    spec=spec,
                    group=group,
                    origin=origin,
                    step=step,
                    stock=earlier,
                    recursive=later,
                    ratio=float(np.median(after / before)),
                    lower=int(np.sum(after < before)),
                    count=len(before),
                )
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--label", default="final")
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.summary:
        results = [item for spec in args.cases for item in paired(spec, args.label)]
        write(args.summary, results)
        print("| Source | Scene | Perturbation | Initial S → R | 16× S → R | Gain S → R | Lower |")
        print("|---|---|---|---:|---:|---:|---:|")
        for entry in results:
            a, b = entry["stock"], entry["recursive"]
            key = str(entry["step"])
            print(
                f"| {entry['spec']} | {entry['group']} | {entry['origin']} | "
                f"{a['rms'][key]:.3f} → {b['rms'][key]:.3f} | "
                f"{a['rms']['16']:.3f} → {b['rms']['16']:.3f} | "
                f"{a['gain']:.2f} → {b['gain']:.2f} | {entry['lower']}/{entry['count']} |"
            )
        return
    cv2.setNumThreads(1)
    for spec in args.cases:
        check(spec, args)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
