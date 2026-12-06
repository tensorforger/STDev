"""Generate fixed-noise 30-step teacher endpoints from the H3 pretraining cache."""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from stdev.data.shard_cache import read_shard_tensors
from stdev.paths import ONLINE_CACHE_DIRECTORY, PAIR_CACHE_DIRECTORY
from stdev.pipelines.flux2.distill.pairs import draw_conditions
from stdev.pipelines.h3_video.distill.student import RUN_NAME, from_final_raw
from stdev.pipelines.h3_video.model import (
    UPSCALE_MODES,
    H3VideoUpscalerTransformer,
    shift_sigmas,
    upscale_mode_index,
)
from stdev.pipelines.h3_video.pretrain.config import BENCHMARK_SAMPLER, draw_clip_shape
from stdev.pipelines.h3_video.pretrain.trainer import crop_and_pad
from stdev.training.run_paths import training_run_paths

Shape = tuple[int, int, int, int]


def cache_index() -> dict[Shape, list[Path]]:
    """Index frozen training shards by mode, target latent length, height and width."""
    locations = defaultdict(list)
    for path in (ONLINE_CACHE_DIRECTORY / "h3_video_data/cache").glob("*/*.vz.safetensors"):
        with safe_open(path, framework="pt") as file:
            source = file.get_tensor("latents_source.shape").tolist()
            target = file.get_tensor("latents_target.shape").tolist()
        locations[(upscale_mode_index(source, target), *target[-3:])].append(path)
    return dict(locations)


@torch.no_grad()
def teacher_endpoint(
    teacher: H3VideoUpscalerTransformer,
    source: torch.Tensor,
    noise: torch.Tensor,
    hff: float,
    guidance: float,
) -> torch.Tensor:
    """Integrate from [1,24,T,H,W] Gaussian noise to a normalized residual, given [1,24,t,h,w] source."""
    device = source.device
    values = torch.tensor([hff], device=device)
    mask = values.isfinite()
    values = values.nan_to_num()
    source = source.bfloat16()
    samples = noise
    sampler = BENCHMARK_SAMPLER
    sigmas = shift_sigmas(torch.linspace(1, 0, sampler.steps + 1, device=device), sampler.shift)
    with torch.autocast("cuda", torch.bfloat16):
        for current, following in zip(sigmas[:-1], sigmas[1:]):
            noisy = samples.bfloat16()
            positive = teacher(noisy, current[None], source, values, mask).float()
            if guidance != 1:
                negative = teacher(
                    noisy, current[None], source, values, torch.zeros_like(mask)
                ).float()
                positive = negative + guidance * (positive - negative)
            samples = samples + (following - current) * positive
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=RUN_NAME)
    args = parser.parse_args()
    paths = training_run_paths(args.run_name)
    paths.create()
    directory = PAIR_CACHE_DIRECTORY / args.run_name
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    teacher = from_final_raw(False, device).eval().requires_grad_(False)
    index = cache_index()
    required = {(mode, frames) for mode in range(len(UPSCALE_MODES)) for frames in (12, 22)}
    missing = required - {key[:2] for key in index}
    if missing:
        raise ValueError(f"H3 pretrain cache lacks mode/length groups {sorted(missing)}")
    existing = sorted(directory.glob("pair_*.safetensors"))
    begin = int(existing[-1].stem.split("_")[1]) + 1 if existing else 0
    generator = random.Random(1729 + begin)
    random.seed(3729 + begin)
    coverage = sorted({key[2:] for key in index})
    generator.shuffle(coverage)
    print(
        f"Final raw step 105670; {len(index)} mode/length/size combinations, {len(coverage)} spatial sizes",
        flush=True,
    )
    modes, lengths = [], []
    number = begin
    while not paths.stop_request.exists() and not paths.training_done.exists():
        if not modes:
            modes = [0] * 20 + [1] * 10 + [2] * 10
            lengths = [12] * 36 + [22] * 4
            generator.shuffle(modes)
            generator.shuffle(lengths)
        mode, frames = modes.pop(), lengths.pop()
        if number < len(coverage):
            height, width = coverage[number]
            if (mode, frames, height, width) not in index:
                available = [key for key in index if key[2:] == (height, width)]
                mode, frames, _, _ = min(available, key=lambda key: (key[0] != mode, key[1] != frames))
        else:
            while True:
                shape = draw_clip_shape(generator, "f39")
                height, width = shape.height // 16, shape.width // 16
                if (mode, frames, height, width) in index:
                    break
        path = generator.choice(index[(mode, frames, height, width)])
        cached = read_shard_tensors(path, ("latents_source", "hff", "variant_index"))
        row = generator.randrange(len(cached["hff"]))
        source = cached["latents_source"][row : row + 1].half().to(device)
        source, valid = crop_and_pad(source, width // source.shape[-1])
        hff, guidance = draw_conditions(generator, float(cached["hff"][row]))
        seed = generator.randrange(2**63 - 1)
        noise = torch.randn(
            (1, 24, frames, height, width),
            device=device,
            generator=torch.Generator(device=device).manual_seed(seed),
        )
        residual = teacher_endpoint(teacher, source, noise, hff, guidance)
        if not residual.isfinite().all():
            raise FloatingPointError(f"Teacher pair {number} is not finite")
        destination = (
            directory
            / f"pair_{number:07d}_{UPSCALE_MODES[mode]}_{frames}_{height}x{width}.safetensors"
        )
        temporary = destination.with_suffix(".tmp")
        save_file(
            {
                "source": source.cpu(),
                "residual": residual.half().cpu(),
                "valid": valid.cpu(),
                "seed": torch.tensor([seed]),
                "hff": torch.tensor([hff]),
                "guidance": torch.tensor([guidance]),
                "variant": cached["variant_index"][row : row + 1].long(),
            },
            temporary,
        )
        temporary.replace(destination)
        first = paths.root / "first_pair.json"
        if not first.exists():
            first.write_text(
                json.dumps({"time": time.time(), "teacher_step": 105670, "weights": "raw"})
            )
        number += 1
        if number == 1 or number % 25 == 0:
            print(f"Generated {number} pairs", flush=True)


if __name__ == "__main__":
    main()
