"""Measure sensitivity to a real generator's latent versus the native projection of its own image."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.nn import functional

from stdev.paths import BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from inputs import AXIS, Native, filename

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generated import COMMIT, GENERATED, OUTPUT, RELEASE, SOURCE, PublicPipe, public, sha256, write

CACHE = BENCHMARK_DATA_DIRECTORY / "ar13_projection"
RESULTS = OUTPUT / "projection"


def residual(image: Tensor) -> Tensor:
    """Per-image RMS of a BCHW difference in its original scale."""
    return image.float().square().mean((1, 2, 3)).sqrt()


def to_byte(image: Tensor) -> Tensor:
    """A floating BCHW unit RGB image to the corresponding byte values."""
    return image.float().mul(255).clamp(0, 255).round().to(torch.uint8)


@torch.inference_mode()
def project(native: Native, codes: Tensor) -> tuple[dict[str, Tensor], dict[str, float]]:
    """BCHW native codes to a collection of CPU codes, two reference images and scalar diagnostics."""
    rgb = to_byte(native.decode(codes))
    projected = native.encode(rgb.float() / 255)
    second = to_byte(native.decode(projected))
    result = {
        "original": codes.cpu(),
        "projection": projected.cpu(),
        "first": rgb.cpu(),
        "second": second.cpu(),
    }
    metrics = dict(
        native_rgb_rms=residual(rgb.float() - second).item(),
        cycle_rms=residual(codes - projected).item(),
    )
    return result, metrics


def summarize(rows: list[dict]) -> dict:
    """Quantiles of per-scene scores with each generator seed contributing one vote."""
    return {
        key: np.quantile([row[key] for row in rows], [0.1, 0.5, 0.9]).tolist()
        for key in rows[0]
        if isinstance(rows[0][key], float)
    }


@torch.inference_mode()
def prepare(source: str) -> None:
    root = CACHE / source
    root.mkdir(parents=True, exist_ok=True)
    native = Native(source)
    scenes = []
    for index, path in enumerate(
        sorted((GENERATED / SOURCE[source] / "latents").glob("*.safetensors"))
    ):
        with safe_open(path, framework="pt") as handle:
            trial = json.loads(handle.metadata()["trial"])
            if (trial["width"], trial["height"]) != (1024, 1024):
                continue
            codes = handle.get_tensor("codes").cuda().float()
        metadata = dict(seed=index, key=path.stem, latent=sha256(path))
        destination = root / (path.stem + ".safetensors")
        if not destination.exists():
            content, stats = project(native, codes)
            tmp = destination.with_suffix(".pending")
            save_file(
                {k: v.contiguous() for k, v in content.items()},
                tmp,
                metadata={"source": json.dumps(metadata), "metrics": json.dumps(stats)},
            )
            tmp.replace(destination)
        with safe_open(destination, framework="pt") as handle:
            info = handle.metadata()
            if json.loads(info["source"]) != metadata:
                raise ValueError(path)
            scenes.append(dict(**metadata, **json.loads(info["metrics"])))
    if len(scenes) != 16:
        raise ValueError((source, len(scenes)))
    codes = np.load(filename(AXIS, source, 1024), mmap_mode="c")
    reference = []
    for i in range(40):
        values = torch.from_numpy(codes[i : i + 1]).cuda().float()
        _, stats = project(native, values)
        reference.append(dict(index=i, **stats))
    result = dict(
        scenes=scenes, reference=reference, generated=summarize(scenes), axis=summarize(reference)
    )
    write(root / "manifest.json", result)
    print(source, result["generated"], result["axis"], flush=True)


def diagnostics(a: Tensor, b: Tensor, first: Tensor, second: Tensor, factor: int) -> dict:
    """Paired BCHW byte images on CUDA. Compare differences after projection to 1024²."""
    a, b = a.float(), b.float()
    low_a = functional.avg_pool2d(a, factor)
    low_b = functional.avg_pool2d(b, factor)
    delta = low_a - low_b
    expected = first.float() - second.float()
    excess = delta - expected
    return dict(
        output_difference=residual(a - b).item(),
        input_scale_difference=residual(delta).item(),
        excess_difference=residual(excess).item(),
        excess_coarse=residual(functional.avg_pool2d(excess, 32)).item(),
        raw_drift=residual(low_a - first).item(),
        projected_drift=residual(low_b - second).item(),
        fine_detail=residual(a - functional.avg_pool2d(a, 3, 1, 1, count_include_pad=False)).item(),
    )


@torch.inference_mode()
def check(spec: str, args: argparse.Namespace) -> None:
    source, size, factor, kind, *extra = spec.split(":")
    root = CACHE / source
    manifest = json.loads((root / "manifest.json").read_text())
    if source not in SOURCE or kind not in (
        "control",
        "native",
        "candidate",
        "translator",
        "upscaler",
    ):
        raise ValueError(spec)
    scale = int(factor)
    calls = int(extra[0]) if extra else 1
    pipe = PublicPipe(source, int(size), calls, scale, kind, args.release)
    folder = RESULTS / args.label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (spec.replace(":", "_") + ".json")
    if path.exists():
        existing = json.loads(path.read_text())
        if existing["files"] != pipe.files or existing["runtime"] != COMMIT:
            raise FileExistsError(path)
        return
    comparisons = []
    for scene in manifest["scenes"]:
        batch = load_file(root / (scene["key"] + ".safetensors"))
        images = []
        for key in ("original", "projection"):
            code = public(source, batch[key])
            image = pipe.decode(pipe.latents(code, scene["seed"]))
            if image.shape != (1, 3, 1024 * scale, 1024 * scale) or not image.isfinite().all():
                raise ValueError((spec, scene["key"], image.shape))
            images.append(to_byte(image))
        measures = diagnostics(*images, batch["first"].cuda(), batch["second"].cuda(), scale)
        comparisons.append({**scene, **measures})
    summary = summarize(comparisons)
    write(
        path, dict(spec=spec, files=pipe.files, runtime=COMMIT, scores=summary, scenes=comparisons)
    )
    print(spec, {k: round(v[1], 4) for k, v in summary.items()}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", nargs="+", choices=SOURCE)
    parser.add_argument("--cases", nargs="+", help="source:size:factor:kind[:calls]")
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--label", default="final")
    args = parser.parse_args()
    if not args.prepare and not args.cases:
        parser.error("Prepare held-out pairs or select a model comparison")
    for source in args.prepare or ():
        prepare(source)
        torch.cuda.empty_cache()
    for spec in args.cases or ():
        check(spec, args)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
