"""Separate the influence of Taiga texture noise and off-mean generator inputs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor

from stdev.paths import RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from generated_check import EFFORTS, ROOT, SOURCES, SUITE, completed, difference, models, path, save
from generated_detail import compare, patches, rms, smooth

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
PILOTS = dict(h3=[106, 112, 172], flux=[115, 105, 179])


def byte_cells(image: Tensor) -> np.ndarray:
    """Clipped [1,3,H,W] nominal unit RGB to a float grid of 16-pixel byte RGB blocks."""
    return patches(image[0].permute(1, 2, 0).mul(255).round().cpu().numpy())


def texture(cells: np.ndarray) -> np.ndarray:
    """Subtract cell means from [number,16,16,3] RGB in byte levels."""
    return cells - cells.mean((1, 2), keepdims=True)


def repeatability(
    first: np.ndarray, second: np.ndarray, reference: np.ndarray, mask: np.ndarray
) -> dict:
    """Measure seed dependence in aligned smooth cells, once per image in RGB byte units."""
    a, b = texture(first[mask]), texture(second[mask])
    target = texture(reference[mask])
    x, y = a - target, b - target
    return dict(
        seed_rms=rms(a - b) / 2**0.5,
        residual_rms=rms(x),
        agreement=float(np.mean(x * y, dtype=np.float64)) / max(1e-12, rms(x) * rms(y)),
    )


@torch.inference_mode()
def check(source: str, index: int, decoders: dict, weights: dict, effort: str, stage: str) -> dict:
    """Measure a fixed set of interventions on an original draw and native mean control."""
    scene = SUITE[index]
    trial = completed(source, scene)
    if not trial:
        raise FileNotFoundError(path(source, scene))
    folder = ROOT / "response" / stage / source / scene.name / effort
    folder.mkdir(exist_ok=True, parents=True)
    stock = decoders["stock"]
    decoder = decoders[effort]
    seed, repeat = 917 + index, 6129 + index
    device = decoder.device
    codes = load_file(path(source, scene), device=str(device))["codes"]
    original = stock.decode(codes.unsqueeze(2)).clamp(0, 1)
    projected = stock.encode(original)
    restored = stock.decode(projected).clamp(0, 1)
    mean = projected.squeeze(2)
    shape = (1, 32, scene.height // 8, scene.width // 8)
    noise = torch.randn(
        shape, generator=torch.Generator(device=device).manual_seed(seed), device=device
    )
    other = torch.randn(
        shape, generator=torch.Generator(device=device).manual_seed(repeat), device=device
    )
    scale = decoder.model.noise
    if scale <= 0 or scale != weights[effort]["network"]["noise"]:
        raise ValueError("Expected a stochastic decoder at its exported noise scale")
    noise = noise * scale
    other = other * scale
    first, second = byte_cells(original), byte_cells(restored)
    mask = smooth(first, second)
    if not mask.any():
        raise ValueError("Need some smooth areas")
    draws = {}
    summary = dict(
        trial=trial,
        seed=seed,
        repeat=repeat,
        stage=stage,
        device=str(device),
        stock=weights["stock"],
        decoder=weights[effort],
        latent_change=float((mean - codes).square().mean().sqrt()),
        cells=int(mask.sum()),
        results={},
    )
    for name, values, field in [
        ("direct", codes, noise),
        ("repeat", codes, other),
        ("half_noise", codes, noise * 0.5),
        ("zero_noise", codes, noise * 0),
        ("half_projected", torch.lerp(codes, mean, 0.5), noise),
        ("projected", mean, noise),
        ("projected_zero", mean, noise * 0),
    ]:
        rgb = decoder.decode(values, noise=field).clamp(0, 1)
        same = restored if name.startswith("projected") else original
        stats = difference(same, rgb)
        cells = byte_cells(rgb)
        reference = second if same is restored else first
        stats.update(compare(reference, cells, mask))
        stats["vs_direct_stock"] = difference(original, rgb)["mae"]
        stats["file"] = save(rgb, folder, name)
        summary["results"][name] = stats
        if name in ("direct", "repeat", "zero_noise"):
            draws[name] = cells
        print(
            source,
            effort,
            scene.name,
            name,
            *(
                round(stats[key], 3)
                for key in ("gradient_ratio", "smooth_edges", "vs_direct_stock")
            ),
            flush=True,
        )
    summary["seed_response"] = repeatability(draws["direct"], draws["repeat"], first, mask)
    summary["texture_change_zero"] = rms(texture(draws["direct"][mask] - draws["zero_noise"][mask]))
    summary["stock"] = dict(
        **summary["stock"],
        original=save(original, folder, "stock"),
        reencoded=save(restored, folder, "stock_mean"),
    )
    (folder / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--efforts", choices=EFFORTS[:2], nargs="+", default=["high"])
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    source = args.source
    stage = "preview" if args.preview else "selected"
    decoders, weights = models(
        source, "cpu" if args.preview else "cuda", PILOTS[source] if args.preview else None
    )
    rows = [
        check(source, i, decoders, weights, level, stage)
        for i in args.indices
        for level in args.efforts
    ]
    if args.write:
        filename = PHASE / f"response_{stage}_{source}.json"
        if filename.exists():
            raise FileExistsError(filename)
        filename.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
