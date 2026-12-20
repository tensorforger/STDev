"""Short RGB and RGBA four-call to one-call endpoint distillation."""

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel

from stdev.pipelines.ayvae.rgb_source import SOURCES, encode_rgb, load_rgb, pair_root
from stdev.pipelines.ayvae.rgba_source import encode_source, load_source
from stdev.pipelines.ayvae.translator import MING_ROOT, QWEN_ROOT, ROOT, align, restore, run, sample
from stdev.pipelines.ayvae.translator_crops import prepare_rgba
from stdev.training.ema import ModelEMA

TEACHERS = ("ming", *SOURCES, "production", "qwen")


def root_for(name: str) -> Path:
    if name == "production":
        return ROOT
    if name == "ming":
        return MING_ROOT
    if name == "qwen":
        return QWEN_ROOT
    return pair_root(name)


def width_for(name: str) -> int:
    if name in SOURCES:
        return SOURCES[name][-1] // 4
    return 32 if name == "production" else 16


def channels_for(name: str) -> int:
    return 48 if name in ("qwen", "ming") else 32


COUNT = 256


def starts(rank: int, indices: list[int], channels: int) -> torch.Tensor:
    """Matched RGB Gaussian and zero alpha starts [B,32 or 48,128,128]."""
    return torch.stack(
        [
            torch.nn.functional.pad(
                torch.randn(
                    32,
                    128,
                    128,
                    device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(91700 + i * 8 + rank),
                ),
                (0, 0, 0, 0, 0, channels - 32),
            )
            for i in indices
        ]
    )


@torch.inference_mode()
def generate(rank: int, name: str) -> None:
    root = root_for(name)
    cache = root / "rf4"
    channels = channels_for(name)
    width = width_for(name)
    cv2.setNumThreads(1)
    model, stats = restore(run(name) / "final.safetensors")
    model.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    if name == "production":
        from stdev.vaes.flux_2_vae import Flux2VAE
        from stdev.weights import WEIGHTS_BY_NAME

        codec = Flux2VAE(
            str(WEIGHTS_BY_NAME["flux2_small_decoder"].local_directory), dtype=torch.bfloat16
        )
    else:
        codec = load_source(name == "ming") if channels == 48 else load_rgb(name)
    files = json.loads(((QWEN_ROOT if name == "production" else root) / "plan.json").read_text())[
        "records"
    ][-1]["files"][rank::8]
    cache.mkdir(exist_ok=True)
    target = np.lib.format.open_memmap(
        cache / f"{rank}.npy", "w+", np.float16, (COUNT + 16, channels + width, 128, 128)
    )
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, COUNT + 16, 2):
            ids = [i, i + 1]
            images = np.stack(
                list(
                    pool.map(
                        lambda j: prepare_rgba(files[j], 1024, 1024, 2700000 + j * 8 + rank), ids
                    )
                )
            )
            pixels = torch.tensor(images, device="cuda").permute(0, 3, 1, 2).float() / 255
            if channels == 48:
                source = encode_source(codec, pixels)
            else:
                generator = torch.Generator(device="cuda").manual_seed(2700000 + i * 8 + rank)
                background = torch.rand((2, 3, 1, 1), device="cuda", generator=generator)
                rgb = torch.lerp(background, pixels[:, :3], pixels[:, 3:])
                source = (
                    codec.encode(rgb)[:, :, 0] if name == "production" else encode_rgb(codec, rgb)
                )
            source = source.half().float()
            zero = torch.zeros(2, device="cuda")
            residual = sample(
                model,
                source,
                align(source, stats),
                starts(rank, ids, channels),
                zero,
                zero.bool(),
                zero + 1,
                calls=4,
            )
            packed = torch.cat(
                [
                    source
                    if name == "production"
                    else torch.nn.functional.pixel_shuffle(source, 2),
                    residual,
                ],
                1,
            ).half()
            assert packed.isfinite().all()
            target[i : i + 2] = packed.cpu().numpy()
            if rank == 0 and i % 32 == 0:
                print(i, time.time(), flush=True)
    target.flush()
    if channels == 48:
        assert np.array_equal(target[:16, :16], np.load(root / f"27_{rank}.holdout.npy")[:, :16])


def train(rank: int, seconds: float, name: str, deadline: float | None) -> None:
    cache = root_for(name) / "rf4"
    width = width_for(name)
    channels = channels_for(name)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    assert dist.get_world_size() == 8
    folder = run(name + ("_rf4" if seconds >= 60 else "_rf4_smoke"))
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder / "final.safetensors").exists()
    pairs = np.load(cache / f"{rank}.npy", mmap_mode="r")
    model, stats = restore(run(name) / "final.safetensors")
    model.train()
    model.checkpointed_blocks = 4
    wrapper = DistributedDataParallel(
        model, device_ids=[rank], gradient_as_bucket_view=True, broadcast_buffers=False
    )
    wrapper.register_comm_hook(None, default_hooks.bf16_compress_hook)
    ema = ModelEMA(model, decay=0.98, warmup_updates=10)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    zero = torch.zeros(2, device="cuda")

    def loss(ids: list[int], net: torch.nn.Module) -> torch.Tensor:
        """Scalar endpoint MSE for two paired examples on the current rank."""
        data = torch.tensor(pairs[ids], device="cuda").float()
        source = (
            data[:, :width]
            if name == "production"
            else torch.nn.functional.pixel_unshuffle(data[:, :width], 2)
        )
        base = align(source, stats)
        initial = starts(rank, ids, channels)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            velocity = net(initial, zero + 1, source, base, zero, zero.bool(), zero + 1)
        return (initial - velocity - data[:, width:]).square().mean()

    @torch.no_grad()
    def validate() -> None:
        total = sum(loss([j, j + 1], ema.ema_model) for j in range(0, 16, 2)) / 64
        dist.all_reduce(total)
        if rank == 0:
            print("validation", step, elapsed, total.item(), flush=True)

    step = 0
    elapsed = 0.0
    validate()
    dist.barrier()
    start = time.monotonic()
    if deadline is not None:
        remaining = torch.tensor(deadline - start, device="cuda")
        dist.broadcast(remaining, 0)
        seconds = remaining.item()
        assert seconds > 60
        if not rank:
            print("training seconds", seconds, flush=True)
    check = 120
    rng = np.random.default_rng(831 + rank)
    while elapsed < seconds:
        if step % 128 == 0:
            order = rng.permutation(np.arange(16, COUNT + 16)).reshape(-1, 2)
        fraction = max(0.0, (elapsed / seconds - 0.25) / 0.75)
        rate = (5e-6 + 9.5e-5 * (1 + math.cos(math.pi * fraction)) / 2) * min(1.0, (step + 1) / 75)
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        value = loss(order[step % 128].tolist(), wrapper)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        ema.update(model)
        step += 1
        clock = torch.tensor(time.monotonic() - start, device="cuda")
        dist.broadcast(clock, 0)
        elapsed = clock.item()
        if step % 20 == 0 or step == 1:
            dist.all_reduce(value.detach())
            if rank == 0:
                print("train", step, elapsed, value.item() / 8, norm.item(), rate, flush=True)
        if elapsed >= check:
            validate()
            check += 120
    if elapsed >= check - 120 + 2:
        validate()
    if rank == 0:
        for variant, weights in [("final", ema.state_dict()), ("raw", model.state_dict())]:
            state = {k: v.bfloat16().cpu() for k, v in weights.items()}
            state.update({"stats." + k: v.cpu() for k, v in stats.items()})
            info = dict(
                config=asdict(model.config),
                kind="flow",
                step=step,
                seconds=elapsed,
                weights="ema" if variant == "final" else "raw",
                stage=name + "_rf4",
                images=step * 16,
                teacher_calls=4,
                calls=1,
                rgb_noise=1,
                alpha_noise=0,
            )
            save_file(
                state, folder / f"{variant}.safetensors", metadata={"translator": json.dumps(info)}
            )
    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--source", choices=TEACHERS, default="qwen")
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    if args.generate or args.deadline:
        generate(rank, args.source)
    if not args.generate:
        torch.cuda.empty_cache()
        train(rank, args.seconds, args.source, args.deadline)


if __name__ == "__main__":
    main()
