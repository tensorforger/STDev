"""Hold native input and initial noise fixed while shrinking each full-frame conditioning path."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor

from stdev.benchmark.run_files import load_run
from stdev.paths import REPOSITORY_ROOT
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.direct import Direct
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/pipelines/taiga"))
from export import network
from probe_context import DIRECTORY, OUTPUT, PHASE, scores


def center(frame: Tensor, size: int) -> Tensor:
    """[B,C,h,w] feature or code grid to the centered [B,C,size,size] subregion."""
    row = (frame.shape[-2] - size) // 2
    column = (frame.shape[-1] - size) // 2
    if min(row, column) < 0:
        raise ValueError((frame.shape, size))
    return frame[:, :, row : row + size, column : column + size].contiguous(
        memory_format=torch.channels_last
    )


def render(
    model: Direct | Bridge | Transport, frame: Tensor, generator: torch.Generator
) -> dict[str, Tensor]:
    """[B,C,1024/s,1024/s] BF16 means to paired [B,3,256,256] signed RGB in each condition."""
    local = center(frame, 256 // model.stride)
    views = {n: center(frame, n // model.stride) for n in (1024, 512, 256)}
    results = {}
    if isinstance(model, Direct):
        grid = model.spatial(frame)
        shared = model.context(frame)
        field = None if grid is None else center(grid, 16)
        results["full"] = model.local(local, shared, field)
        for side in (512, 256):
            window = views[side]
            reduced = model.context(window)
            if field is None:
                results[f"both_{side}"] = model.local(local, reduced)
            else:
                spatial = center(model.spatial(window), 16)
                results[f"affine_{side}"] = model.local(local, reduced, field)
                results[f"spatial_{side}"] = model.local(local, shared, spatial)
                results[f"both_{side}"] = model.local(local, reduced, spatial)
        if grid is not None:
            constant = grid.float().mean((2, 3), keepdim=True).to(grid.dtype)
            constant = constant.expand_as(field).contiguous(memory_format=torch.channels_last)
            results["spatial_mean"] = model.local(local, shared, constant)
        return results
    noise = torch.randn(len(frame), 32, 32, 32, generator=generator) * model.noise
    base = center(model.base(frame), 32) if isinstance(model, Transport) else None
    for side, view in views.items():
        if isinstance(model, Bridge):
            pixels = model.predict(local, center(model.condition(view), 16), noise)
        else:
            shared = model.guidance(center(model.context(view), 16))
            raw = model.sample(base, shared, noise)
            pixels = model.rgb(model.readout_inputs(local, raw))
        results["full" if side == 1024 else f"both_{side}"] = pixels
    return results


def summarize(current: Tensor, reference: Tensor) -> dict:
    """[N,4] PSNR, bias, absolute error and RMS change to paired summary statistics."""
    delta = current[:, 0] - reference[:, 0]
    return dict(
        psnr=current[:, 0].mean().item(),
        color_bias=current[:, 1].mean().item(),
        mae=current[:, 2].mean().item(),
        rms_change=current[:, 3].square().mean().sqrt().item(),
        delta=delta.mean().item(),
        se=(delta.std() / len(delta) ** 0.5).item(),
        worse=delta.lt(0).float().mean().item(),
    )


@torch.inference_mode()
def probe(index: int, count: int, checkpoint: str) -> None:
    """Keep the same central codes for all 128 independent 4KLSDB diagnostic photos."""
    plan = load_run(PHASE / "runs" / f"run_{index:04d}.py").plan
    weights = load_file(plan.output() / "checkpoints" / f"{checkpoint}.safetensors")
    family, options, weights = network(plan, weights)
    model = {"bridge": Bridge, "direct": Direct, "transport": Transport}[family](
        plan.source, **options
    )
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False).to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    images = np.load(DIRECTORY / "rgb.npy", mmap_mode="r")
    latents = np.load(DIRECTORY / f"{plan.source}.npy", mmap_mode="r")
    if not 2 <= count <= min(len(images), len(latents)):
        raise ValueError(count)
    pairs = {}
    generator = torch.Generator().manual_seed(81814)
    for start in range(0, count, 4):
        part = slice(start, min(start + 4, count))
        truth = torch.tensor(images[part, 416:608, 416:608]).permute(0, 3, 1, 2).float() / 255
        codes = torch.tensor(latents[part]).to(
            dtype=torch.bfloat16, memory_format=torch.channels_last
        )
        variants = render(model, codes, generator)
        center_rgb = {key: center(x, 192).float() * 0.5 + 0.5 for key, x in variants.items()}
        for key, pixels in center_rgb.items():
            rms = ((pixels - center_rgb["full"]) ** 2).mean((1, 2, 3)).sqrt() * 255
            metrics = torch.stack([*scores(pixels, truth), rms], 1)
            if not torch.isfinite(metrics).all():
                raise ValueError((index, key))
            pairs.setdefault(key, []).append(metrics)
    rows = {key: torch.cat(blocks) for key, blocks in pairs.items()}
    info = dict(
        number=index,
        source=plan.source,
        effort=plan.effort,
        family=family,
        count=count,
        checkpoint=checkpoint,
        noise=getattr(model, "noise", None),
        calls=getattr(model, "calls", int(family == "bridge")),
        seed=81814,
        results={key: summarize(row, rows["full"]) for key, row in rows.items()},
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    path = OUTPUT / f"ablate_{index:04d}_{checkpoint}_{count}.json"
    with path.open("x") as stream:
        stream.write(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(
        index,
        info["source"],
        {k: round(r["delta"], 4) for k, r in info["results"].items()},
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=int)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--checkpoint", default="model")
    args = parser.parse_args()
    for index in args.runs:
        probe(index, args.count, args.checkpoint)


if __name__ == "__main__":
    main()
