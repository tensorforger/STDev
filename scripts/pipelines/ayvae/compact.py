"""Train the two independent AR11 pruned one-step students on shared, rolling RF labels."""

import argparse
import json
import os
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from stdev.pipelines.ayvae.cache import read_rows
from stdev.pipelines.ayvae.compact import pool, produce, project, run, student_config
from stdev.pipelines.ayvae.pretrain.config import TEACHER_HASH, read_json, write_json
from stdev.pipelines.ayvae.pretrain.state import Clock, snapshot
from stdev.pipelines.ayvae.rf import RUN, GuidedAyUpscaler, groups, objective
from stdev.training.ema import ModelEMA
from stdev.training.run_paths import training_run_paths

DURATION = 18000.0
INTERVAL = 1800.0


def train(size: int, smoke: bool) -> None:
    paths = training_run_paths(run(size, smoke))
    paths.create()
    if (paths.root / "finished.json").exists():
        print("Already finished", paths.root)
        return
    dist.init_process_group("nccl", timeout=timedelta(minutes=12))
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == (4 if size == 100 else 1)
    torch.cuda.set_device(rank)
    torch.manual_seed(812)
    root = pool(smoke)
    checkpoints = sorted(paths.checkpoints.glob("checkpoint_*.pt"))
    parent = training_run_paths(RUN).checkpoints / "checkpoint_000002810.pt"
    saved = torch.load(
        checkpoints[-1] if checkpoints else parent, map_location="cpu", weights_only=True, mmap=True
    )
    assert saved["teacher_sha256"] == TEACHER_HASH
    stats = {k: v.cuda() for k, v in saved["statistics"].items()}
    config = student_config(size, tuple(saved["model_config"]["residual_std"]))
    model = GuidedAyUpscaler(config)
    if checkpoints:
        model.load_state_dict(saved["model"])
    else:
        model.load_state_dict(
            {k: project(k, saved["ema"][k], v.shape) for k, v in model.state_dict().items()}
        )
    model.to(device="cuda", memory_format=torch.channels_last)
    ema = ModelEMA(model, decay=0.999, warmup_updates=100)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    clock = Clock()
    epoch = offset = 0
    cursors = []
    counts = Counter()
    if checkpoints:
        ema.ema_model.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        clock = Clock(**saved["state"])
        ema.updates = clock.step
        epoch, offset, cursors = saved["cursor"]
        counts.update(saved["counts"])
    del saved
    wrapper = (
        DistributedDataParallel(model, device_ids=[rank], gradient_as_bucket_view=True)
        if world > 1
        else model
    )
    if world > 1:
        wrapper.register_comm_hook(None, default_hooks.bf16_compress_hook)
    writer = None
    if rank == 0:
        writer = SummaryWriter(str(paths.tensorboard), purge_step=clock.step + 1)
        print("ready", paths.root, clock, sum(p.numel() for p in model.parameters()), flush=True)
        for i in range(3):
            deadline = time.monotonic() + 900
            while not (root / f"ready{i}.json").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("No teacher data")
                time.sleep(1)
    dist.barrier(device_ids=[rank])
    start = time.monotonic() - clock.seconds
    blocks = []
    last = int(clock.seconds // INTERVAL)
    peak = 0.001 if size == 100 else 0.0015
    while True:
        done = clock.step >= 4 if smoke else clock.seconds >= DURATION
        flags = torch.tensor(
            [int((paths.control / action).exists()) for action in ("stop", "pause", "checkpoint")],
            device="cuda",
        )
        dist.broadcast(flags, src=0)
        stop, pause, manual = flags.tolist()
        if smoke and clock.step == 2 and not checkpoints:
            stop = True
        due = int(clock.seconds // INTERVAL) > last
        if done or stop or pause or manual or due:
            last = int(clock.seconds // INTERVAL)
            if rank == 0:
                writer.flush()
                snap = snapshot(paths, clock, -size, model, ema, stats)
                label = (
                    "final"
                    if done
                    else f"minute_{30 * last:03d}"
                    if due
                    else f"manual_{clock.step}"
                )
                target = paths.snapshots / f"{label}.safetensors"
                if not target.exists():
                    os.link(snap, target)
                path = paths.checkpoints / f"checkpoint_{clock.step:09d}.pt"
                summary = dict(
                    **asdict(clock),
                    size=size,
                    parameters=sum(p.numel() for p in model.parameters()),
                    world=world,
                    counts=dict(counts),
                    parent=RUN,
                    checkpoint=path.name,
                    epoch=epoch,
                    cursors=cursors,
                )
                if not path.exists():
                    temporary = path.with_suffix(".tmp")
                    with temporary.open("wb") as f:
                        torch.save(
                            dict(
                                state=asdict(clock),
                                counts=dict(counts),
                                cursor=(epoch, offset, cursors),
                                model_config=asdict(config),
                                teacher_sha256=TEACHER_HASH,
                                model=model.state_dict(),
                                ema=ema.ema_model.state_dict(),
                                statistics=stats,
                                optimizer=optimizer.state_dict(),
                                index=-size,
                            ),
                            f,
                        )
                        f.flush()
                        os.fsync(f.fileno())
                    temporary.replace(path)
                write_json(path.with_suffix(".json"), summary)
                if not smoke and (due or done):
                    write_json(
                        paths.root / "jobs" / f"{label}.json",
                        dict(label=label, step=clock.step, axis=done or last % 2 == 0),
                    )
                if last == 7 and due:
                    archive = paths.checkpoints / "before_decay.pt"
                    if not archive.exists():
                        os.link(path, archive)
                for old in sorted(paths.checkpoints.glob("checkpoint_*.pt"))[:-2]:
                    old.unlink()
                (paths.control / "checkpoint").unlink(missing_ok=True)
                paths.stop_request.unlink(missing_ok=True)
                print("saved", label, summary, flush=True)
                if done:
                    write_json(paths.root / "finished.json", summary)
            dist.barrier(device_ids=[rank])
            if done or stop:
                break
            while pause:
                time.sleep(2)
                flag = torch.tensor(
                    [int((paths.control / "pause").exists() and not paths.stop_request.exists())],
                    device="cuda",
                )
                dist.broadcast(flag, src=0)
                pause = flag.item()
            start = time.monotonic() - clock.seconds
            continue
        if not blocks or offset == len(blocks):
            if blocks:
                epoch += 1
                offset = 0
                cursors = []
            current = torch.tensor(
                [read_json(root / f"ready{i}.json")["count"] for i in range(3)], device="cuda"
            )
            dist.broadcast(current, src=0)
            latest = current.tolist()
            if not cursors or any(a - b > 26 for a, b in zip(latest, cursors)):
                cursors = latest
                offset = 0
            pending = []
            folders = {}
            for i, limit in enumerate(cursors):
                for number in range(max(0, limit - 10), limit):
                    folder = root / f"{i}_{number}"
                    rows = read_rows(folder / "rows.jsonl")
                    pending.extend(rows)
                    folders.update({r.digest: folder for r in rows})
            blocks = groups(pending, epoch)
            if smoke:
                blocks.sort(key=lambda b: max(r.tokens for r in b), reverse=True)
            if offset == len(blocks):
                continue
        block = blocks[offset]
        total = sum(r.tokens for r in block)
        rate = peak * min(
            1.0, (clock.step + 1) / 1000, max(0.0, (1 - clock.seconds / DURATION) / 0.30)
        )
        optimizer.param_groups[0]["lr"] = rate
        metrics = torch.zeros(3, device="cuda")
        for index in range(rank, len(block), world):
            row = block[index]
            model.checkpointed_blocks = max(
                0, config.depth - (13 * 2**30) // (row.tokens * config.width * 78)
            )
            with wrapper.no_sync() if world > 1 and index + world < len(block) else nullcontext():
                loss = objective(wrapper, row, stats, folders[row.digest])
                (loss[0] * (world * row.tokens / total)).backward()
                metrics.add_(loss.detach(), alpha=row.tokens / total)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ema.update(model)
        dist.all_reduce(metrics)
        torch.cuda.synchronize()
        elapsed = torch.tensor(time.monotonic() - start, dtype=torch.float64, device="cuda")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        clock.seconds = elapsed.item()
        clock.step += 1
        clock.images += len(block)
        clock.tokens += total
        offset += 1
        if rank == 0:
            counts.update(r.name for r in block)
            loss, rgb, alpha = metrics.tolist()
            record = dict(
                **asdict(clock),
                lr=rate,
                loss=loss,
                rgb=rgb,
                alpha=alpha,
                norm=norm.item(),
                tokens_s=clock.tokens / clock.seconds,
                peak_gib=torch.cuda.max_memory_reserved() / 2**30,
                epoch=epoch,
            )
            with (paths.logs / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            for k, v in record.items():
                writer.add_scalar("student/" + k, v, clock.step)
            if smoke or clock.step % 50 == 0 or clock.step == 1 or clock.seconds >= DURATION:
                write_json(paths.root / "status.json", record)
                print(record, flush=True)
    if writer:
        writer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--size", type=int, choices=(100, 20))
    choice.add_argument("--produce", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    if args.size:
        train(args.size, args.smoke)
    else:
        produce(args.produce, args.smoke)
