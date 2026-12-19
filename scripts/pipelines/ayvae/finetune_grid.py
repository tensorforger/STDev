"""Specialize a completed Steppe–AyVAE base on the four shifted solver times."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from stdev.pipelines.ayvae.finetuning import (
    ARMS,
    GRID,
    PARENT,
    STEP,
    WORLD,
    batches,
    draw_levels,
    velocity_loss,
)
from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.pretrain.config import (
    BASE_MODEL,
    RUN,
    TEACHER_HASH,
    activation_checkpoints,
    write_json,
)
from stdev.pipelines.ayvae.scaling import config
from stdev.training.run_paths import training_run_paths

DURATION = 1800.0


def export(model: AyUpscaler, stats: dict[str, torch.Tensor], path: Path, summary: dict) -> None:
    """Save BF16 network, FP32 calibration vectors [1,48,1,1] and unambiguous parent metadata."""
    tensors = {"stats." + k: v.cpu().contiguous() for k, v in stats.items()}
    for key, v in model.state_dict().items():
        tensors["raw." + key] = (
            v.detach()
            .to(device="cpu", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
            .contiguous()
        )
    temporary = path.with_suffix(".tmp")
    save_file(tensors, temporary, metadata={"steppe": json.dumps(summary)})
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-name", default="ayvae_grid_v1")
    parser.add_argument(
        "--compare", action="store_true", help="Four synchronized two-GPU noise schedules"
    )
    args = parser.parse_args()
    dist.init_process_group("nccl", timeout=timedelta(minutes=8))
    device = dist.get_rank()
    assert dist.get_world_size() == WORLD
    torch.cuda.set_device(device)
    workers = 2 if args.compare else WORLD
    group = dist.group.WORLD
    arm = "grid"
    if args.compare:
        for index, name in enumerate(ARMS):
            members = [2 * index, 2 * index + 1]
            subgroup = dist.new_group(members)
            if device in members:
                group, arm = subgroup, name
        args.run_name += "_" + arm
    rank = dist.get_rank(group)
    paths = training_run_paths(args.run_name + ("_smoke" if args.smoke else ""))
    if paths.root == PARENT.root or (paths.snapshots / "final.safetensors").exists():
        raise ValueError("Choose a fresh output run")
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(712)
    paths.create()
    saved = torch.load(
        PARENT.checkpoints / f"checkpoint_{STEP:09d}.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    assert saved["teacher_sha256"] == TEACHER_HASH and saved["index"] == BASE_MODEL
    assert (
        saved["state"]["step"] == STEP
        and saved["state"]["images"] // (saved["reuse"] * saved["window_size"]) < 116
    )
    stats = {k: v.cuda() for k, v in saved["statistics"].items()}
    settings = saved["model_config"]
    model = AyUpscaler(config(BASE_MODEL, tuple(settings["residual_std"])))
    model.load_state_dict(saved["model"], strict=True)
    del saved
    model.to(device="cuda", memory_format=torch.channels_last)
    wrapper = DistributedDataParallel(
        model, device_ids=[device], process_group=group, gradient_as_bucket_view=True
    )
    wrapper.register_comm_hook(group, default_hooks.bf16_compress_hook)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=2e-5, betas=(0.9, 0.95), weight_decay=0.05, fused=True
    )
    blocks = batches(0)
    if args.smoke:
        blocks = sorted(blocks, key=lambda b: b[-1][1].tokens)
        blocks = [blocks[-1], blocks[0], blocks[len(blocks) // 2], blocks[-2]]
    draws = random.Random(234891)
    order = random.Random(4511)
    torch.cuda.manual_seed(98063 + rank)
    step = 0
    tokens = 0
    seconds = 0.0
    counts = Counter()
    variants = Counter()
    digest = hashlib.sha256()
    writer = SummaryWriter(str(paths.tensorboard)) if rank == 0 else None
    if rank == 0:
        print("Ready", paths.root, "world", workers, "distribution", arm, flush=True)
    torch.cuda.reset_peak_memory_stats()
    dist.barrier(device_ids=[device])
    torch.cuda.synchronize()
    start = time.monotonic()
    while seconds < DURATION:
        if step and step % len(blocks) == 0:
            if args.smoke:
                break
            blocks = batches(step // len(blocks))
        block = blocks[step % len(blocks)]
        total = sum(r.tokens for _, r in block)
        levels = draw_levels(arm, order, draws)
        rate = 2e-5 * min(
            1.0, max(1 / 128, seconds / DURATION) * 128 / 12, (1 - seconds / DURATION) * 128 / 80
        )
        optimizer.param_groups[0]["lr"] = rate
        stats_loss = torch.zeros(3, device="cuda")
        for position in range(rank, WORLD, workers):
            pair = block[position]
            model.checkpointed_blocks = activation_checkpoints(BASE_MODEL, pair[1].tokens)
            with wrapper.no_sync() if position + workers < WORLD else nullcontext():
                loss = velocity_loss(wrapper, pair, stats, levels[position])
                portion = pair[1].tokens / total
                (loss[0] * (workers * portion)).backward()
                stats_loss.add_(loss.detach(), alpha=portion)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        dist.all_reduce(stats_loss, group=group)
        torch.cuda.synchronize()
        elapsed = torch.tensor(time.monotonic() - start, dtype=torch.float64, device="cuda")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        seconds = elapsed.item()
        step += 1
        tokens += total
        if rank == 0:
            counts.update(r.name for _, r in block)
            variants.update(r.variant for _, r in block)
            for _, r in block:
                digest.update(r.digest.encode())
            total_loss, rgb, alpha = stats_loss.tolist()
            record = dict(
                step=step,
                seconds=seconds,
                images=step * WORLD,
                tokens=tokens,
                lr=rate,
                loss=total_loss,
                rgb=rgb,
                alpha=alpha,
                norm=norm.item(),
                tokens_s=tokens / seconds,
            )
            with (paths.logs / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(dict(record, levels=levels)) + "\n")
            for key, value in record.items():
                writer.add_scalar("grid/" + key, value, step)
            if step % 25 == 0 or step == 1 or args.smoke or seconds >= DURATION:
                write_json(paths.root / "status.json", record)
                print(record, flush=True)
    peak = torch.tensor(torch.cuda.max_memory_reserved() / 2**30, device="cuda")
    dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=group)
    if rank == 0:
        writer.close()
        summary = dict(
            parent_run=RUN,
            parent_step=STEP,
            initial_weights="raw",
            step=step,
            seconds=seconds,
            tokens=tokens,
            images=step * WORLD,
            grid=GRID if arm == "grid" else None,
            distribution=arm,
            counts=counts,
            variants=variants,
            data_digest=digest.hexdigest(),
            peak_reserved_gib=peak.item(),
            world=workers,
            batch=WORLD,
            model_config=settings,
            index=BASE_MODEL,
            teacher_sha256=TEACHER_HASH,
        )
        export(model, stats, paths.snapshots / "final.safetensors", summary)
        write_json(paths.root / "finished.json", summary)
        print("Completed", summary, flush=True)
    dist.barrier(device_ids=[device])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
