"""Check whether the largest tile differences follow geometry or numerical precision."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from stdev.paths import EXPORTS_DIRECTORY
from stdev.vaes.taiga import TaigaDecoder, decoder_name

sys.path.insert(0, str(Path(__file__).parent))
from generated_check import digest
from generated_inputs import path
from generated_tiles import PHASE, TRIALS, regions

TYPES = {
    "optimized": torch.bfloat16,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}
NAMES = ("textile_large", "border_linework")


def identity(source: str, effort: str, scene: str) -> dict:
    """Reuse the recorded latent, noise seed, package and location of the earlier peak."""
    records = json.loads((PHASE / f"generated_tiles_{source}_{effort}.json").read_bytes())
    (row,) = [
        r for r in records if r["state"] == "device" and r["core"] == 512 and r["scene"] == scene
    ]
    return row


@torch.inference_mode()
def evaluate(source: str, effort: str, smoke: bool) -> dict:
    """Compare full and tiled decodes with identical noise at each precision."""
    device = "cpu" if smoke else "cuda"
    cores = (128, 192) if smoke else (512, 768)
    package = EXPORTS_DIRECTORY / decoder_name(source, effort)
    weights = digest(package)
    if not smoke:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    records = []
    images = {}
    anchors = {}
    full_optimized = {}
    for name in NAMES:
        old = identity(source, effort, name)
        (scene,) = [t for t in TRIALS if t.name == name]
        checkpoint = path(source, scene)
        if old["weights"] != weights or old["draw"] != digest(checkpoint):
            raise ValueError("Changed package or generator latent")
        codes = load_file(checkpoint)["codes"]
        if smoke:
            stride = 16 if source == "h3" else 8
            codes = codes[..., : 304 // stride, : 336 // stride].contiguous()
        images[name] = codes
        anchors[name] = old
    for kind, dtype in TYPES.items():
        if smoke and kind == "optimized":
            continue
        model = TaigaDecoder(package, device=device, dtype=dtype)
        if kind == "optimized":
            model = model.accelerated()
        for name, codes in images.items():
            old = anchors[name]
            reference = model.decode(codes, seed=old["seed"])
            if not torch.isfinite(reference).all():
                raise ValueError((name, kind, "nonfinite full frame"))
            reference = reference.clamp(0, 1)
            if name not in full_optimized:
                full_optimized[name] = reference.cpu()
            against = (reference - full_optimized[name].to(reference.device)).abs() * 255
            for core in cores:
                tiled = model.decode(codes, core=core, seed=old["seed"])
                if not torch.isfinite(tiled).all():
                    raise ValueError((name, kind, "nonfinite tile"))
                delta = 255 * (tiled.clamp(0, 1) - reference)
                stats = regions(delta, core)
                x, y = (141, 113) if smoke else (old["x"], old["y"])
                distance = min(
                    abs(v - edge - step)
                    for v, size in ((x, stats["width"]), (y, stats["height"]))
                    for edge in range(core, size, core)
                    for step in (-1, 0)
                )
                change = float(delta[0, :, y, x].abs().max())
                if kind == "optimized" and core == 512:
                    assert math.isclose(stats["mae"], old["mae"], abs_tol=0.001)
                    assert math.isclose(stats["peak"], old["peak"], abs_tol=0.01)
                    assert (
                        math.isclose(change, old["peak"], abs_tol=0.01)
                        and distance == old["distance"]
                    )
                records.append(
                    dict(
                        scene=name,
                        source=source,
                        effort=effort,
                        kind=kind,
                        core=core,
                        weights=weights,
                        draw=old["draw"],
                        seed=old["seed"],
                        anchor_x=x,
                        anchor_y=y,
                        anchor_distance=distance,
                        anchor_change=change,
                        full_change=float(against.mean()),
                        full_peak=float(against.max()),
                        **stats,
                    )
                )
                print(
                    source,
                    effort,
                    name,
                    kind,
                    core,
                    "tile",
                    f"{stats['mae']:.6f}",
                    "peak",
                    f"{stats['peak']:.4f}",
                    "previous pixel",
                    f"{change:.4f}",
                    flush=True,
                )
                del delta, tiled
            del reference, against
        del model
        if not smoke:
            torch.cuda.empty_cache()
    return dict(
        source=source,
        effort=effort,
        device=device if smoke else torch.cuda.get_device_name(),
        tf32=False,
        records=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("h3", "flux"))
    parser.add_argument("effort", choices=("high", "medium"))
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--smoke", action="store_true")
    options.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.source, args.effort, args.smoke)
    if args.write:
        file = PHASE / f"tile_precision_{args.source}_{args.effort}.json"
        if file.exists() and json.loads(file.read_bytes()) != result:
            raise ValueError("Keep the previous precision checks")
        file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
