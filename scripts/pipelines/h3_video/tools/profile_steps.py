"""
Preflight profiler of the H3 video trainer loop (docs/compiled_training_preflight.md, steps 1 and 3): runs the trainer's
own data path (token class choice, data loaders, crop/pad, checkpointing switch, compiled DDP model, optimizer) for
--steps iterations after warm_compile and times every FULL iteration (class choice to optimizer step, wall clock), split
into host-side time before the forward, GPU fwd/bwd and optimizer. Each iteration also records the graphs dynamo
compiled during it: any compile after warm_compile is a mid-training recompile (all ranks wait for it).
Run with TORCH_LOGS=recompiles to get the guard failure of each recompile in the log.

Usage (1 rank, or 2+ ranks for the DDP check; s1m first, then the production size):
    CUDA_VISIBLE_DEVICES=0 TORCH_LOGS=recompiles .venv/bin/python -m torch.distributed.run --nproc-per-node 1
        --master-port 29590 scripts/pipelines/h3_video/tools/profile_steps.py --data-run-name h3_video_data
        --model-size s1m --steps 400
Prints one json line per iteration (rank 0) and a summary: tokens/s per GPU (wall and fwd/bwd only), host ms per
iteration, compiled graphs after warm-up, slow iterations.
"""

import os

os.environ.setdefault("NCCL_CUMEM_HOST_ENABLE", "0")

import argparse
import json
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as distributed
from torch._dynamo.utils import counters
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel

from stdev.pipelines.h3_video.model import (
    UPSCALE_MODES,
    H3VideoUpscalerTransformer,
    upscale_mode_index,
)
from stdev.pipelines.h3_video.pretrain.config import (
    DYNAMO_CACHE_SIZE_LIMIT,
    MODEL_SIZES,
    RESIDUAL_MEAN,
    RESIDUAL_STD,
    checkpointed_blocks_for,
    forward_batch_size_for,
)
from stdev.pipelines.h3_video.pretrain.trainer import (
    TRAINING_DTYPE,
    choose_token_class,
    crop_and_pad,
    make_data_loaders,
    sample_training_sigmas,
    warm_compile,
)
from stdev.training.run_paths import data_run_paths

SLOW_ITERATION_SECONDS = 5.0


def compiled_graphs() -> int:
    return int(counters["stats"]["unique_graphs"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-run-name", required=True)
    parser.add_argument("--model-size", default="s1m", choices=sorted(MODEL_SIZES))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument(
        "--output", type=Path, default=None, help="json with all iteration records (rank 0)"
    )
    arguments = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    distributed.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    rank, world_size = distributed.get_rank(), distributed.get_world_size()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = DYNAMO_CACHE_SIZE_LIMIT
    # Same order as the trainer: data workers are forked before the compile threads exist.
    loaders = make_data_loaders(data_run_paths(arguments.data_run_name), rank, 0)
    iterators = {name: iter(loader) for name, loader in loaders.items()}

    config = MODEL_SIZES[arguments.model_size]
    model = H3VideoUpscalerTransformer(config, RESIDUAL_MEAN, RESIDUAL_STD).to(device)
    model.compile_blocks(dynamic=True)
    distributed_model = DistributedDataParallel(
        model, device_ids=[local_rank], gradient_as_bucket_view=True
    )
    distributed_model.register_comm_hook(None, default_hooks.bf16_compress_hook)
    settings = sorted(
        {
            checkpointed_blocks_for(arguments.model_size, tokens, config.depth)
            for tokens in (1, 20_000, 45_000, 95_000)
        }
    )
    start = time.perf_counter()
    warm_compile(model, distributed_model, device, settings)
    graphs_after_warmup = compiled_graphs()
    if rank == 0:
        parameters = sum(parameter.numel() for parameter in model.parameters())
        print(
            f"profile: {arguments.model_size} {parameters / 1e6:.2f}M parameters, {world_size} ranks, warm_compile "
            f"{time.perf_counter() - start:.0f}s, {graphs_after_warmup} graphs, checkpointing settings {settings}",
            flush=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)

    records = []
    seen_shapes: set[tuple[int, ...]] = set()
    for step in range(arguments.steps):
        torch.cuda.synchronize()
        graphs_before = compiled_graphs()
        iteration_start = time.perf_counter()
        token_class = choose_token_class(step, 0)
        batch = next(iterators[token_class.name])
        latents_source = batch["latents_source"].to(device, non_blocking=True)
        latents_target = batch["latents_target"].to(device, non_blocking=True)
        hff = batch["hff"].to(device, non_blocking=True)
        batch_size, _, frames, height, width = latents_target.shape
        tokens = batch_size * frames * height * width
        upscale_mode = UPSCALE_MODES[upscale_mode_index(latents_source.shape[2:], latents_target.shape[2:])]
        latents_source, valid = crop_and_pad(latents_source, width // latents_source.shape[-1])
        weight = valid[:, None, None].float()
        residual = model.to_residual(latents_target, latents_source) * weight
        noise = torch.randn_like(residual)
        sigmas = sample_training_sigmas(batch_size, device)
        blend = sigmas[:, None, None, None, None]
        noisy = (1.0 - blend) * residual + blend * noise
        mask = torch.rand(batch_size, device=device) >= 0.1
        forward_batch_size = forward_batch_size_for(arguments.model_size, batch_size, tokens, world_size)
        checkpointed = checkpointed_blocks_for(arguments.model_size, tokens * forward_batch_size // batch_size, config.depth)
        model.checkpointed_blocks = checkpointed
        host_seconds = time.perf_counter() - iteration_start
        torch.cuda.synchronize()
        compute_start = time.perf_counter()
        forward_seconds = 0.0
        target_velocity = noise - residual
        with distributed_model.no_sync() if world_size == 1 else nullcontext():
            for start in range(0, batch_size, forward_batch_size):
                part = slice(start, start + forward_batch_size)
                torch.cuda.synchronize()
                forward_start = time.perf_counter()
                with torch.autocast("cuda", dtype=TRAINING_DTYPE):
                    velocity = distributed_model(noisy[part], sigmas[part], latents_source[part], hff[part], mask[part])
                torch.cuda.synchronize()
                forward_seconds += time.perf_counter() - forward_start
                loss = ((velocity.float() - target_velocity[part]).square() * weight[part]).mean()
                (loss * (forward_batch_size / batch_size)).backward()
        torch.cuda.synchronize()
        compute_seconds = time.perf_counter() - compute_start
        optimizer_start = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        end = time.perf_counter()
        shape = (batch_size, frames, height, width, checkpointed)
        record = {
            "step": step,
            "class": token_class.name,
            "mode": upscale_mode,
            "shape": shape,
            "forward_batch_size": forward_batch_size,
            "tokens": tokens,
            "iteration_seconds": end - iteration_start,
            "host_seconds": host_seconds,
            "compute_seconds": compute_seconds,
            "forward_seconds": forward_seconds,
            "optimizer_seconds": end - optimizer_start,
            "new_graphs": compiled_graphs() - graphs_before,
            "new_shape": shape not in seen_shapes,
        }
        seen_shapes.add(shape)
        records.append(record)
        if rank == 0:
            print(json.dumps(record), flush=True)

    gathered: list[list[dict]] = [[] for _ in range(world_size)]
    distributed.all_gather_object(gathered, records)
    if rank == 0:
        summarize(gathered, arguments)
    distributed.destroy_process_group()
    os._exit(0)


def summarize(gathered: list[list[dict]], arguments: argparse.Namespace) -> None:
    world_size = len(gathered)
    records = gathered[0]
    steady = records[len(records) // 10 :]
    tokens = sum(record["tokens"] for record in steady)
    wall = sum(record["iteration_seconds"] for record in steady)
    compute = sum(record["compute_seconds"] for record in steady)
    host_ms = 1000 * sum(record["host_seconds"] for record in steady) / len(steady)
    optimizer_ms = 1000 * sum(record["optimizer_seconds"] for record in steady) / len(steady)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for record in steady:
        by_class[record["class"]].append(record)
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for record in steady:
        by_mode[record.get("mode", "spatiotemporal")].append(record)
    for name in sorted(by_mode):
        group = by_mode[name]
        mode_tokens = sum(record["tokens"] for record in group)
        mode_compute = sum(record["compute_seconds"] for record in group)
        print(f"  mode {name}: {len(group)} iterations, {mode_tokens / mode_compute / 1e3:.0f}k tokens/s fwd/bwd")
    for name in sorted(by_class):
        group = by_class[name]
        class_tokens = sum(record["tokens"] for record in group)
        class_compute = sum(record["compute_seconds"] for record in group)
        print(
            f"  {name}: {len(group)} iterations, {class_tokens / class_compute / 1e3:.0f}k tokens/s fwd/bwd"
        )
    # Rank imbalance: per iteration, slowest rank's forward over the mean (no gradient sync in the forward; the
    # backward of fast ranks includes waiting for the slowest one).
    ratios = []
    for step in range(len(steady)):
        times = [
            rank_records[len(records) // 10 + step]["forward_seconds"] for rank_records in gathered
        ]
        ratios.append(max(times) / (sum(times) / world_size))
    recompiles = [
        (record["step"], record["shape"], record["new_graphs"])
        for record in records
        if record["new_graphs"]
    ]
    slow = [
        (record["step"], record["shape"], round(record["iteration_seconds"], 1))
        for record in records
        if record["iteration_seconds"] > SLOW_ITERATION_SECONDS
    ]
    print(
        f"profile summary ({arguments.model_size}, {world_size} ranks, rank 0, last 90% of {len(records)} iterations):\n"
        f"  tokens/s per GPU: {tokens / wall / 1e3:.1f}k wall, {tokens / compute / 1e3:.1f}k fwd/bwd only "
        f"(wall / fwd-bwd = {compute / wall:.0%})\n"
        f"  host before forward {host_ms:.1f} ms/iteration, optimizer {optimizer_ms:.1f} ms/iteration\n"
        f"  rank imbalance (slowest / mean forward): mean {sum(ratios) / len(ratios):.2f}, max {max(ratios):.2f}\n"
        f"  graphs compiled after warm_compile: {recompiles or 'none'}\n"
        f"  iterations > {SLOW_ITERATION_SECONDS:.0f} s: {slow or 'none'}",
        flush=True,
    )
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(gathered))


if __name__ == "__main__":
    main()
