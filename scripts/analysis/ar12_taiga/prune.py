"""Select a shallower one-step decoder on training crops while preserving attention phases."""

import argparse
import json
import sys

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY
from stdev.pipelines.taiga.bridge import Bridge

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar12_taiga"))
from bridge_v1 import load_original, transfer
from multiscale_v1 import crop_spatial
from photos import RGB, TAIGA


def crops(source: str, count: int, size: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """Return training means [B,C,h,w], pixel origins [B,2] and signed RGB [B,3,S,S]."""
    rng = np.random.default_rng(seed)
    candidates = json.loads((TAIGA / "index.json").read_text())
    rows = rng.choice(len(candidates), size=count, replace=False)
    origins = rng.integers((1024 - size) // 64 + 1, size=(count, 2)) * 64
    frames = []
    rgb = []
    for row, (y, x) in zip(rows, origins, strict=True):
        shard, sample = candidates[row]
        frames.append(np.load(TAIGA / f"{source}_{shard:03d}.npy", mmap_mode="r")[sample])
        rgb.append(
            np.load(RGB / f"{shard:03d}.npy", mmap_mode="r")[sample, y : y + size, x : x + size]
        )
    return (
        torch.from_numpy(np.stack(frames)).to(torch.bfloat16, memory_format=torch.channels_last),
        torch.from_numpy(origins),
        torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).float() / 127.5 - 1,
    )


def representations(
    model: Bridge, frames: Tensor, origins: Tensor, size: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Full native [B,C,h,w] means and [B,2] origins to [B,S/8,S/8,D] tokens and two [B,32,S/8,S/8] inputs."""
    stride = model.stride
    codes = crop_spatial(frames, origins, size // stride, size // stride, stride)
    grid = crop_spatial(model.condition(frames), origins, size // 16, size // 16, 16)
    noise = model.noise_for(codes)
    aligned = model.align(codes)
    if stride == 16:
        aligned = functional.pixel_shuffle(aligned, 2)
    shared = model.context.output(functional.pixel_shuffle(model.context.upsample(grid), 2))
    tokens = shared + model.start(torch.cat((noise.to(aligned.dtype), aligned), 1))
    return tokens.movedim(1, -1).contiguous(), aligned, noise


def sequence(model: Bridge, tokens: Tensor, indices: list[int]) -> list[Tensor]:
    """Propagate [B,H,W,D] stride-eight tokens through the specified subsequence and retain each state."""
    trace = [tokens]
    for i in indices:
        trace.append(model.blocks[i](trace[-1]))
    return trace


def velocity(model: Bridge, tokens: Tensor) -> Tensor:
    """Project the final [B,H,W,D] tokens onto the normalized residual velocity [B,32,H,W]."""
    return model.end(model.norm(tokens)).movedim(-1, 1).float()


def evaluate(source: str, count: int, size: int, seed: int) -> dict:
    torch.manual_seed(seed)
    model = Bridge(source)
    transfer(model, *load_original(source))
    model.eval().to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    frames, origins, image = crops(source, 2 * count, size, seed)
    tokens, aligned, noise = representations(model, frames, origins, size)
    current = list(range(len(model.blocks)))
    target = torch.cat(
        [velocity(model, sequence(model, part, current)[-1]) for part in tokens.split(count)]
    )
    results = []
    while len(current) >= 4:
        trace = sequence(model, tokens[:count], current)
        measured = velocity(model, sequence(model, tokens[count:], current)[-1])
        raw = aligned[count:].float() + (noise[count:] - measured) * model.std.float()
        raw = raw * model.scale.float() + model.center.float()
        decoded = model.rgb(raw.to(torch.bfloat16, memory_format=torch.channels_last)).float()
        mse = ((decoded.clamp(-1, 1) - image[count:]) * 0.5).square().mean((1, 2, 3))
        check = float((measured - target[count:]).square().mean().sqrt())
        score = float(-10 * mse.log10().mean())
        print(
            source,
            len(current),
            current,
            "RMS",
            round(check, 4),
            "PSNR",
            round(score, 3),
            flush=True,
        )
        candidates = []
        for start in range(len(current) - 1):
            hidden = trace[start]
            for index in current[start + 2 :]:
                hidden = model.blocks[index](hidden)
            difference = velocity(model, hidden) - target[:count]
            candidates.append(float(difference.square().mean().sqrt()))
        choice = int(np.argmin(candidates))
        results.append(
            dict(
                indices=current, validation_rms=check, validation_psnr=score, removal_rms=candidates
            )
        )
        current = current[:choice] + current[choice + 2 :]
    return dict(
        source=source, calibration=count, validation=count, crop=size, seed=seed, results=results
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["h3", "flux"])
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--seed", type=int, default=25071)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    if not 64 <= args.size <= 1024 or args.size % 64 or args.count < 1:
        raise ValueError(args)
    torch.set_num_threads(args.threads)
    result = evaluate(args.source, args.count, args.size, args.seed)
    path = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / f"pruning_{args.source}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
