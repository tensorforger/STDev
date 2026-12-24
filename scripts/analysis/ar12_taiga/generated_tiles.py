"""Locate worst full-versus-tile changes in the selected native generator draws."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional

from stdev.paths import EXPORTS_DIRECTORY
from stdev.vaes.taiga import TaigaDecoder, decoder_name

sys.path.insert(0, str(Path(__file__).parent))
from border_inputs import PARTIAL
from check_state import noise_field
from generated_check import EFFORTS, PHASE, SOURCES, digest, save
from generated_inputs import ROOT, SUITE, path

TRIALS = (SUITE[0], *SUITE[12:], *PARTIAL)
MODES = (("device", 512), ("host", 512), ("device", 384))
CROP = 144


def boundary_distance(size: int, core: int, device: torch.device) -> Tensor:
    """Return [size] integer distances from the nearest pixel adjacent to an internal join."""
    indices = torch.arange(size, device=device)
    borders = torch.arange(core, size, core, device=device)
    return torch.minimum(
        (indices[:, None] - borders).abs(), (indices[:, None] + 1 - borders).abs()
    ).amin(1)


def regions(delta: Tensor, core: int) -> dict:
    """Inspect signed tiled minus full RGB [1,3,H,W] in 0–255 levels after clipping."""
    if not bool(torch.isfinite(delta).all()) or min(delta.shape[-2:]) <= core:
        raise ValueError("Expected finite images and one or more joins on both axes")
    height, width = delta.shape[-2:]
    magnitudes = delta.abs()[0]
    maxima = magnitudes.amax(0)
    y, x = divmod(int(maxima.argmax()), width)
    x_distance = boundary_distance(width, core, delta.device)
    y_distance = boundary_distance(height, core, delta.device)
    distances = torch.minimum(y_distance[:, None], x_distance)
    adjacent = distances < 8
    derivatives = []
    joins = []
    for axis in (-1, -2):
        gradients = delta.diff(dim=axis).abs().transpose(axis, -1)
        derivatives.append(gradients.reshape(-1))
        joins.append(gradients[..., core - 1 :: core].reshape(-1))
    blocks = functional.avg_pool2d(magnitudes, 16, 8).mean(0)
    result = dict(
        height=height,
        width=width,
        pixels=width * height,
        x=x,
        y=y,
        left=max(0, min(x - CROP // 2, width - CROP)),
        top=max(0, min(y - CROP // 2, height - CROP)),
        distance=int(distances[y, x]),
        peak=float(maxima.max()),
        mae=float(magnitudes.mean()),
        peak_block_mae=float(blocks.max()),
        join_gradient=float(torch.cat(joins).mean()),
        all_gradient=float(torch.cat(derivatives).mean()),
        adjacent=int(adjacent.sum()),
        adjacent_mae=float(magnitudes[:, adjacent].mean()),
        interior_mae=float(magnitudes[:, ~adjacent].mean()),
    )
    for threshold in (8, 16, 32):
        hits = maxima > threshold
        result[f"over_{threshold}"] = int(hits.sum())
        result[f"adjacent_over_{threshold}"] = int((hits & adjacent).sum())
    return result


def examples(full: Tensor, tiled: Tensor, stats: dict, folder: Path) -> dict:
    """Store a paired crop of clipped unit RGB images [1,3,H,W] and the amplified residual."""
    folder.mkdir(exist_ok=True, parents=True)
    y = stats["top"]
    x = stats["left"]
    region = (..., slice(y, y + CROP), slice(x, x + CROP))
    examples = dict(
        full=full[region], tiled=tiled[region], difference=(full[region] - tiled[region]).abs() * 8
    )
    return {key: save(value, folder, key) for key, value in examples.items()}


@torch.inference_mode()
def study(source: str, effort: str) -> list[dict]:
    """Check the same decoder draws as the native generator and partial-window galleries."""
    decoder = TaigaDecoder.from_effort(source, effort).accelerated()
    weight = digest(EXPORTS_DIRECTORY / decoder_name(source, effort))
    direct = decoder.metadata["architecture"] == "direct"
    rows = []
    for scene in TRIALS:
        stage = "masked" if scene in PARTIAL else "selected"
        report = json.loads((ROOT / stage / source / scene.name / "review.json").read_bytes())
        settings = report["settings"]
        trial = settings["trial"]
        seed = settings["seed"]
        code_path = path(source, scene)
        if settings["weights"][effort]["sha256"] != weight or digest(code_path) != trial["sha256"]:
            raise ValueError("Generator draw or decoder package changed")
        codes = load_file(code_path)["codes"]
        shared = noise_field(decoder, codes, seed)
        full = decoder.decode(codes, seed=seed).clamp(0, 1)
        for where, core in MODES:
            if where == "host":
                tiled = decoder.decode(
                    codes,
                    core=core,
                    noise=shared,
                    offload_state=True,
                    token_group=4 if direct else 2,
                    pin_tokens=not direct,
                    destination=decoder.device,
                )
            else:
                tiled = decoder.decode(codes, core=core, seed=seed)
            tiled = tiled.clamp(0, 1)
            stats = regions((tiled - full) * 255, core)
            if where == "device" and core == 512:
                original = report["efforts"][effort]
                if not math.isclose(
                    stats["mae"], original["tiled"]["mae"], abs_tol=0.001
                ) or not math.isclose(stats["peak"], original["tile_max"], abs_tol=0.01):
                    raise ValueError((scene.name, stats, original["tile_max"]))
            folder = ROOT / "tile_crops" / source / effort / scene.name / f"{where}_{core}"
            hashes = examples(full, tiled, stats, folder)
            rows.append(
                dict(
                    source=source,
                    effort=effort,
                    scene=scene.name,
                    core=core,
                    state=where,
                    seed=seed,
                    generator_seed=trial["seed"],
                    weights=weight,
                    draw=trial["sha256"],
                    files=hashes,
                    **stats,
                )
            )
        print(
            source,
            effort,
            scene.name,
            "max",
            round(rows[-3]["peak"], 2),
            "distance",
            rows[-3]["distance"],
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("effort", nargs="+", choices=EFFORTS)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for effort in args.effort:
        records = study(args.source, effort)
        if args.write:
            filename = PHASE / f"generated_tiles_{args.source}_{effort}.json"
            if filename.exists() and json.loads(filename.read_bytes()) != records:
                raise ValueError(f"Preserve the original measurements at {filename}")
            filename.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
