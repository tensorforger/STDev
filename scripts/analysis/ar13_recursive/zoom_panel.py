"""Measure accumulation and texture across real translated photos and untouched generator latents."""

import argparse
import gc
import hashlib
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generated import GENERATED, SOURCE, native
from zoom import (
    AXIS,
    COMMIT,
    OUTPUT,
    RELEASE,
    SIDES,
    PublicPipe,
    TranslateSettings,
    center,
    filename,
    measure,
    public,
    save,
    sequence,
    sha256,
    write,
)

ROOT = OUTPUT / "zoom_panel"
AXIS_ROWS = tuple(int(i) for i in np.linspace(0, 999, 32).round())


def scenes(source: str, smoke: bool) -> Iterator[tuple[str, int, Tensor, Tensor, str]]:
    """Yield identifier, seed, CPU BCHW latent, [1,3,1024,1024] unit RGB and input digest."""
    pixels = np.load(AXIS / "rgb.npy", mmap_mode="r")
    means = np.load(filename(AXIS, source, 1024), mmap_mode="r")
    for index in (720,) if smoke else AXIS_ROWS:
        digest = hashlib.sha256(means[index])
        digest.update(pixels[index])
        image = torch.tensor(pixels[index], device="cuda").permute(2, 0, 1)[None].float() / 255
        codes = public(source, torch.tensor(means[index : index + 1]))
        yield f"axis_{index:04d}", index, codes, image, digest.hexdigest()
    found = 0
    for index, path in enumerate(
        sorted((GENERATED / SOURCE[source] / "latents").glob("*.safetensors"))
    ):
        with safe_open(path, framework="pt") as weights:
            trial = json.loads(weights.metadata()["trial"])
            if (trial["width"], trial["height"]) != (1024, 1024):
                continue
        codes, image, _ = native(path, source)
        yield "generated_" + path.stem, 3000 + index, codes, image, sha256(path)
        found += 1
        if smoke:
            return
    if found != 16:
        raise ValueError((source, found))


def additional(image: Tensor, previous: Tensor | None, anchor: Tensor, factor: int) -> dict:
    """Detect new drift from the first translation and repeated phase patterns in unit RGB crops."""
    projected = functional.avg_pool2d(image, factor)
    delta = (projected - center(anchor, 1024 // factor)) * 255
    bias = delta.mean((0, 2, 3))
    current = image.reshape(1, 3, 64, 16, 64, 16).mean((0, 2, 4))
    pattern = current - current.mean((-2, -1), keepdim=True)
    result = {
        "translation_drift": float(delta.square().mean().sqrt()),
        "translation_bias": float(bias.abs().mean()),
        "phase_rms": float(pattern.square().mean().sqrt() * 255),
    }
    if previous is not None:
        contrast = ((functional.avg_pool2d(image, 2) - center(previous, 512)) * 255).abs()
        result["previous_p99"] = float(contrast.quantile(0.99))
    return result


def summarize(rows: list[dict]) -> dict:
    """Quantiles over equally weighted scenes, keeping native generated and clean inputs separate."""
    groups = {}
    for family in ("axis", "generated"):
        group = {}
        for scale in SIDES:
            values = [r["values"][str(scale)] for r in rows if r["key"].startswith(family + "_")]
            if not values:
                raise ValueError(family)
            group[str(scale)] = dict(
                count=len(values),
                metrics={
                    name: np.quantile([value[name] for value in values], [0.1, 0.5, 0.9]).tolist()
                    for name, item in values[0].items()
                    if isinstance(item, float)
                },
            )
        groups[family] = group
    return groups


@torch.inference_mode()
def check(args: argparse.Namespace, spec: str) -> None:
    source, size, kind = spec.split(":")
    if source not in SOURCE or kind not in ("native", "control", "upscaler", "candidate"):
        raise ValueError(spec)
    pipe = PublicPipe(source, int(size), 1, 16, kind, args.release)
    folder = ROOT / ("smoke" if args.smoke else args.label) / spec.replace(":", "_")
    folder.mkdir(exist_ok=True, parents=True)
    identity = dict(
        spec=spec,
        files=pipe.files,
        runtime=COMMIT,
        context=args.context,
        translation_seed=917,
        offset=args.offset,
        hff=-1.0,
        guidance=1.0,
    )
    rows = []
    start = time.monotonic()
    for key, index, codes, rgb, digest in scenes(source, args.smoke):
        path = folder / f"{key}.json"
        seeds = [index + args.offset + level * 100000 for level in range(4)]
        meta = dict(key=key, inputs=digest, seeds=seeds, identity=identity)
        if path.exists():
            prior = json.loads(path.read_text())
            if any(prior[k] != v for k, v in meta.items()):
                raise FileExistsError(path)
            rows.append(prior)
            continue
        if pipe.translator is not None:
            codes = pipe.translator.translate(codes, TranslateSettings(seed=917))
        record = {}
        previous = anchor = None
        example = args.smoke or (len(rows) in (0, 8, 16, 24, 32, 36, 40, 44))
        if example:
            (folder / key).mkdir(exist_ok=True)
            save(folder / key / "input.png", rgb)
        for factor, extent, image in sequence(pipe, codes, seeds, args.context):
            if factor == 1:
                anchor = image
            if example:
                save(folder / key / f"{factor}x.png", image)
            scores = measure(image, rgb, previous, factor)
            scores.update(additional(image, previous, anchor, factor))
            scores["absolute_bias"] = float(np.mean(np.abs(scores["input_bias"])))
            scores["retained"] = extent
            record[str(factor)] = scores
            previous = image
        values = dict(**meta, values=record)
        write(path, values)
        rows.append(values)
    if len(rows) != (2 if args.smoke else 48):
        raise ValueError((spec, len(rows)))
    summary = summarize(rows)
    write(folder / "summary.json", dict(identity=identity, summary=summary, rows=rows))
    print(spec, len(rows), time.monotonic() - start, flush=True)
    for group in summary:
        metrics = summary[group]["16"]["metrics"]
        print(group, {k: round(v[1], 3) for k, v in metrics.items()}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--label", default="final")
    parser.add_argument("--cases", nargs="+", required=True, help="source:size:kind")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--context", type=int, choices=(1024, 2048), default=2048)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for spec in args.cases:
        check(args, spec)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
