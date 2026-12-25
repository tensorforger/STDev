"""Measure native latent round-trip drift on actual generations and controlled perturbations."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from inputs import AXIS, Native, filename

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive/shift"
GENERATED = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga/generated"
ORIGINS = {"flux2": "flux", "h3image": "h3"}


def energy(image: Tensor) -> dict[str, float]:
    """Return scalar residual diagnostics for one normalized BCHW latent or RGB image."""
    raster = image.float()
    avg = functional.avg_pool2d(raster, 4)
    fine = raster[..., 1:, 1:] - raster[..., :-1, 1:] - raster[..., 1:, :-1] + raster[..., :-1, :-1]
    return {
        "rms": raster.square().mean().sqrt().item(),
        "smooth": avg.square().mean().sqrt().item(),
        "detail": fine.square().mean().sqrt().item() / 2,
        "peak": raster.abs().max().item(),
    }


def analyze(codec: Native, codes: Tensor) -> dict:
    """Measure drift through two consecutive native decodes of a [1,C,h,w] normalized code."""
    pixels = codec.decode(codes).clamp(0, 1)
    encoded = codec.encode(pixels)
    second = codec.decode(encoded).clamp(0, 1)
    metrics = {
        "input": energy(codes),
        "cycle": energy(encoded - codes),
        "rgb": energy(255 * (pixels - second)),
    }
    return {
        f"{name}_{key}": value for name, result in metrics.items() for key, value in result.items()
    }


def summarize(rows: list[dict]) -> dict:
    """Report percentiles over images without pooling the pixels from different output dimensions."""
    return {
        key: [float(v) for v in np.quantile([r[key] for r in rows], (0.1, 0.5, 0.9))]
        for key in rows[0]
        if isinstance(rows[0][key], float)
    }


def write(path: Path, result: dict) -> None:
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", required=True, choices=ORIGINS)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for source in args.sources:
        codec = Native(source)
        destination = ROOT / source
        if args.smoke:
            destination = destination / "smoke"
        destination.mkdir(parents=True, exist_ok=True)
        names = sorted((GENERATED / ORIGINS[source] / "latents").glob("*.safetensors"))
        if len(names) != 40:
            raise ValueError(source)
        summaries = {}
        values = []
        for name in names[:2] if args.smoke else names:
            with safe_open(name, framework="pt") as stream:
                value = stream.get_tensor("codes").cuda().float()
                settings = json.loads(stream.metadata()["trial"])
            record = dict(
                scene=name.stem,
                height=settings["height"],
                width=settings["width"],
                **analyze(codec, value),
            )
            values.append(record)
        write(destination / "generated.json", dict(rows=values))
        summaries["generated"] = summarize(values)
        for variant in ("", "_cycle", "_mild", "_noisy", "_jpeg", "_double"):
            path = filename(AXIS, source, 512, variant)
            if not path.exists():
                continue
            original = torch.from_numpy(np.load(path, mmap_mode="c"))
            data = []
            for index in range(2 if args.smoke else args.count):
                x = original[index : index + 1].cuda().float()
                data.append(dict(index=index, **analyze(codec, x)))
            label = variant[1:] if variant else "clean"
            write(destination / (label + ".json"), dict(rows=data))
            summaries[label] = summarize(data)
        write(destination / "metrics.json", summaries)
        for key, row in summaries.items():
            print(
                source,
                key,
                "median",
                [
                    round(row[k][1], 4)
                    for k in ("input_rms", "cycle_rms", "cycle_detail", "cycle_smooth", "rgb_rms")
                ],
                flush=True,
            )
        del codec
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
