"""One hour of endpoint fine-tuning with resumable FP32 state and dual inference snapshots."""

import argparse
import json
import os
import random
import time
from collections import Counter
from dataclasses import asdict
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from stdev.pipelines.ayvae.finetuning import (
    PARENT,
    STEP,
    WORLD,
    batches,
    draw_levels,
    velocity_loss,
)
from stdev.pipelines.ayvae.pretrain.config import (
    BASE_MODEL,
    RUN,
    TEACHER_HASH,
    activation_checkpoints,
    write_json,
)
from stdev.pipelines.ayvae.pretrain.state import Clock, snapshot
from stdev.pipelines.ayvae.scaling import build
from stdev.training.run_paths import training_run_paths

DURATION = 3600.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="ayvae_edge_v1")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    paths = training_run_paths(args.run_name + ("_smoke" if args.smoke else ""))
    if paths.root == PARENT.root or (paths.root / "finished.json").exists():
        raise ValueError("Expected an unfinished fine-tuning run")
    paths.create()
    dist.init_process_group("nccl", timeout=timedelta(minutes=12))
    rank = dist.get_rank()
    assert dist.get_world_size() == WORLD
    torch.cuda.set_device(rank)
    checkpoints = sorted(paths.checkpoints.glob("checkpoint_*.pt"))
    resume = bool(checkpoints)
    source = checkpoints[-1] if resume else PARENT.checkpoints / f"checkpoint_{STEP:09d}.pt"
    state = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
    assert state["teacher_sha256"] == TEACHER_HASH and state["index"] == BASE_MODEL
    settings = state["model_config"]
    model, ema, optimizer = build(BASE_MODEL, tuple(settings["residual_std"]))
    model.load_state_dict(state["model"])
    ema.ema_model.load_state_dict(state["ema"] if resume else state["model"])
    stats = {k: v.cuda() for k, v in state["statistics"].items()}
    wrapper = DistributedDataParallel(model, device_ids=[rank], gradient_as_bucket_view=True)
    wrapper.register_comm_hook(None, default_hooks.bf16_compress_hook)
    recipe = dict(
        parent_run=RUN,
        parent_step=STEP,
        distribution="endpoint",
        training_seconds=DURATION,
        world=WORLD,
        smoke=args.smoke,
        windows=[116, 117, 118],
        ema_decay=ema.decay,
        ema_warmup=ema.warmup_updates,
    )
    clock = Clock()
    draws = random.Random(234891)
    order = random.Random(4511)
    counts = Counter()
    variants = Counter()
    torch.cuda.manual_seed(98063 + rank)
    if resume:
        assert state["recipe"] == recipe
        clock = Clock(**state["state"])
        optimizer.load_state_dict(state["optimizer"])
        ema.updates = clock.step
        torch.cuda.set_rng_state(state["cuda_rng"][rank])
        torch.set_rng_state(state["cpu_rng"])
        draws.setstate(state["draws"])
        order.setstate(state["order"])
        counts.update(state["counts"])
        variants.update(state["variants"])
    else:
        assert (
            state["state"]["step"] == STEP
            and state["state"]["images"] // (state["reuse"] * state["window_size"]) < 116
        )
    del state
    blocks = batches(0)
    if args.smoke:
        blocks.sort(key=lambda b: b[-1][1].tokens)
        blocks = [blocks[-1], blocks[0], blocks[len(blocks) // 2], blocks[-2]]
    elif clock.step >= len(blocks):
        blocks = batches(clock.step // len(blocks))
    writer = None
    log_path = paths.logs / "metrics.jsonl"
    if rank == 0:
        if resume and log_path.exists():
            lines = log_path.read_text().splitlines()[: clock.step]
            log_path.write_text("".join(line + "\n" for line in lines))
        writer = SummaryWriter(str(paths.tensorboard), purge_step=clock.step + 1)
        print("ready", source, recipe, clock, flush=True)
    dist.barrier(device_ids=[rank])
    start = time.monotonic() - clock.seconds
    last_save = int(clock.seconds // 900)
    while True:
        done = clock.step >= 4 if args.smoke else clock.seconds >= DURATION
        flags = torch.zeros(3, dtype=torch.int32, device="cuda")
        if rank == 0:
            flags.copy_(
                torch.tensor(
                    [
                        paths.stop_request.exists(),
                        (paths.control / "pause").exists(),
                        (paths.control / "checkpoint").exists(),
                    ]
                )
            )
        dist.broadcast(flags, src=0)
        stop, pause, manual = flags.tolist()
        if args.smoke and clock.step == 2 and not resume:
            stop = True
        if done or stop or pause or manual or int(clock.seconds // 900) > last_save:
            rng = torch.cuda.get_rng_state().cuda()
            states = torch.empty(WORLD * rng.numel(), dtype=torch.uint8, device="cuda")
            dist.all_gather_into_tensor(states, rng)
            if rank == 0:
                writer.flush()
                path = paths.checkpoints / f"checkpoint_{clock.step:09d}.pt"
                summary = dict(
                    **asdict(clock),
                    **recipe,
                    counts=dict(counts),
                    variants=dict(variants),
                    checkpoint=path.name,
                )
                if not path.exists():
                    payload = dict(
                        recipe=recipe,
                        state=asdict(clock),
                        index=BASE_MODEL,
                        model_config=settings,
                        teacher_sha256=TEACHER_HASH,
                        model=model.state_dict(),
                        ema=ema.ema_model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        statistics=stats,
                        cuda_rng=states.cpu().view(WORLD, -1),
                        cpu_rng=torch.get_rng_state(),
                        order=order.getstate(),
                        draws=draws.getstate(),
                        counts=dict(counts),
                        variants=dict(variants),
                    )
                    temporary = path.with_suffix(".tmp")
                    with temporary.open("wb") as file:
                        torch.save(payload, file)
                        file.flush()
                        os.fsync(file.fileno())
                    temporary.replace(path)
                write_json(path.with_suffix(".json"), summary)
                snap = snapshot(paths, clock, BASE_MODEL, model, ema, stats)
                label = "final" if done else f"at_{clock.step:09d}"
                target = paths.snapshots / f"{label}.safetensors"
                if not target.exists():
                    os.link(snap, target)
                for old in sorted(paths.checkpoints.glob("checkpoint_*.pt"))[:-2]:
                    old.unlink()
                print("saved", path, clock, flush=True)
                (paths.control / "checkpoint").unlink(missing_ok=True)
                paths.stop_request.unlink(missing_ok=True)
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
            last_save = int(clock.seconds // 900)
            start = time.monotonic() - clock.seconds
            continue
        if clock.step and clock.step % len(blocks) == 0:
            blocks = batches(clock.step // len(blocks))
        block = blocks[clock.step % len(blocks)]
        total = sum(row.tokens for _, row in block)
        levels = draw_levels("endpoint", order, draws)
        assert levels.count(1.0) == 2
        progress = clock.seconds / DURATION if not args.smoke else clock.step / 3
        rate = 2e-5 * min(1.0, max(1 / 128, progress) * 128 / 12, (1 - progress) * 128 / 80)
        optimizer.param_groups[0]["lr"] = rate
        pair = block[rank]
        model.checkpointed_blocks = activation_checkpoints(BASE_MODEL, pair[1].tokens)
        loss = velocity_loss(wrapper, pair, stats, levels[rank])
        portion = pair[1].tokens / total
        (loss[0] * (WORLD * portion)).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ema.update(model)
        metrics = loss.detach() * portion
        dist.all_reduce(metrics)
        torch.cuda.synchronize()
        elapsed = torch.tensor(time.monotonic() - start, dtype=torch.float64, device="cuda")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        clock.seconds = elapsed.item()
        clock.step += 1
        clock.images += WORLD
        clock.tokens += total
        if rank == 0:
            counts.update(r.name for _, r in block)
            variants.update(r.variant for _, r in block)
            overall, rgb, alpha = metrics.tolist()
            record = dict(
                **asdict(clock),
                lr=rate,
                loss=overall,
                rgb=rgb,
                alpha=alpha,
                norm=norm.item(),
                tokens_s=clock.tokens / clock.seconds,
                peak_gib=torch.cuda.max_memory_reserved() / 2**30,
                mean_sigma=sum(levels) / WORLD,
                pure_noise=levels.count(1.0) / WORLD,
            )
            with log_path.open("a") as log:
                log.write(json.dumps(dict(record, levels=levels)) + "\n")
            for key, value in record.items():
                writer.add_scalar("edge/" + key, value, clock.step)
            if clock.step % 25 == 0 or clock.step == 1 or args.smoke or clock.seconds >= DURATION:
                write_json(paths.root / "status.json", record)
                print(record, flush=True)
    if writer:
        writer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
