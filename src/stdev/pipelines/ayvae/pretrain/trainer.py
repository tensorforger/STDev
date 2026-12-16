"""Time-synchronized multi-resolution AyVAE DDP pretraining."""

import argparse
import faulthandler
import os
import signal
import threading
import time
from contextlib import nullcontext
from datetime import timedelta

import torch
import torch.distributed as distributed
from safetensors.torch import load_file
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel

from stdev.pipelines.ayvae.cache import standardized
from stdev.pipelines.ayvae.pretrain.config import (
    BASE_MODEL,
    REUSE,
    RUN,
    STATISTICS,
    TRAIN_SECONDS,
    TRAINERS,
    WINDOW,
    activation_checkpoints,
    milestones,
    training_schedule,
    window_directory,
    write_json,
)
from stdev.pipelines.ayvae.pretrain.metrics import Metrics
from stdev.pipelines.ayvae.pretrain.state import (
    checkpoint,
    publish_cursor,
    queue_checks,
    restore,
    snapshot,
    status,
)
from stdev.pipelines.ayvae.pretrain.stream import Stream
from stdev.pipelines.ayvae.scaling import SHAPES, build, fake, prepare, update
from stdev.storage.checkpoints import latest_checkpoint
from stdev.training.run_paths import data_run_paths, training_run_paths


def flow(
    model: DistributedDataParallel, source: torch.Tensor, residual: torch.Tensor, hff: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """[1,48,h,w] standardized source, [1,48,2h,2w] residual and [1] HFF in [0,1] to scalar loss and [5] metrics."""
    noise = torch.randn_like(residual)
    sigma = torch.randn(1, device="cuda").sigmoid()
    noisy = residual.lerp(noise, sigma[:, None, None, None])
    mask = torch.rand(1, device="cuda") >= 0.1
    with torch.autocast("cuda", torch.bfloat16):
        prediction = model(noisy, sigma, source, hff, mask)
    squared = (prediction.float() - (noise - residual)).square()
    loss = squared.mean()
    errors = squared.detach()
    frame = torch.stack(
        (loss.detach(), errors[:, :32].mean(), errors[:, 32:].mean(), sigma[0], mask[0].float())
    )
    return loss, frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=RUN)
    parser.add_argument("--data-run-name", default=RUN)
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    smoke = args.max_steps > 0
    if not smoke and (args.tiny or args.no_upload or args.start_seconds or args.eager):
        parser.error("Test options require --max-steps")
    if smoke and args.run_name == RUN:
        parser.error("Use a separate run name for a smoke test")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.backends.cudnn.benchmark = False
    distributed.init_process_group(
        "nccl", device_id=torch.device("cuda", rank), timeout=timedelta(minutes=20)
    )
    world = distributed.get_world_size()
    if not smoke and world != TRAINERS:
        raise ValueError(f"This schedule needs {TRAINERS} training devices")
    index = 0 if args.tiny else BASE_MODEL
    paths = training_run_paths(args.run_name)
    data = data_run_paths(args.data_run_name)
    paths.create()
    terminate = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: terminate.set())
    signal.signal(signal.SIGINT, lambda *_: terminate.set())
    faulthandler.register(signal.SIGUSR1)
    saved_path = latest_checkpoint(paths.checkpoints)
    if saved_path:
        stats = torch.load(saved_path, map_location="cpu", weights_only=True, mmap=True)[
            "statistics"
        ]
        statistics = {key: value.cuda() for key, value in stats.items()}
        del stats
    else:
        statistics = load_file(STATISTICS, device=f"cuda:{rank}")
    scales = tuple((statistics["residual"] / statistics["scale"]).flatten().tolist())
    model, ema, optimizer = build(index, scales)
    clock, rng = restore(paths, data, index, model, ema, optimizer, statistics)
    if not saved_path:
        clock.seconds = args.start_seconds
    if rank == 0:
        if not smoke:
            publish_cursor(data, paths, clock)
        status(paths, clock, "warming", restored=str(saved_path) if saved_path else None)
        print(
            "warmup",
            model.config.width,
            model.config.depth,
            "step",
            clock.step,
            "images",
            clock.images,
            "time",
            clock.seconds,
            flush=True,
        )
    stream = Stream(data, clock.images, rank, world)
    if not args.eager:
        prepare(model)
        for height, width in SHAPES[rank::world] + ((2048, 2048),):
            model.checkpointed_blocks = activation_checkpoints(index, height * width // 64)
            fake(model, height, width).backward()
            model.zero_grad(set_to_none=True)
    model.checkpointed_blocks = 0
    wrapper = DistributedDataParallel(model, device_ids=[rank], gradient_as_bucket_view=True)
    wrapper.register_comm_hook(None, default_hooks.bf16_compress_hook)
    metrics = Metrics(paths, data, clock)
    if rng is None:
        torch.cuda.manual_seed(287 + 1909 * rank)
    else:
        torch.cuda.set_rng_state(rng)
    distributed.barrier()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    save_due, upload_due, hour = False, False, 0
    paused = False
    waiting = False
    if not rank:
        print("training start", clock.step, clock.seconds, flush=True)
    while True:
        accumulation, rate = training_schedule(clock.seconds)
        complete = clock.seconds >= TRAIN_SECONDS
        limit = smoke and clock.step >= args.max_steps
        requests = []
        if not rank:
            requests = sorted((paths.control / "requests").glob("*.json"))
            next_window = (clock.images + world * accumulation - 1) // (REUSE * WINDOW)
            flags = [
                terminate.is_set() or paths.stop_request.exists() or complete or limit,
                (paths.control / "pause").exists(),
                bool(requests),
                (paths.control / "checkpoint").exists(),
                not (window_directory(data, next_window) / "rows.jsonl").exists(),
            ]
            command = torch.tensor(flags, dtype=torch.int32, device="cuda")
        else:
            command = torch.empty(5, dtype=torch.int32, device="cuda")
        distributed.broadcast(command, 0)
        stop, pause, checks, manual, missing = command.tolist()
        entering = pause and not paused
        save = save_due or stop or entering or manual
        if save or hour or checks:
            metrics.log(clock, accumulation, rate)
            if rank == 0:
                status(paths, clock, "saving")
                if hour or checks or entering or stop:
                    snap = snapshot(paths, clock, index, model, ema, statistics)
                    queue_checks(paths, clock, snap, hour, requests)
            if save:
                upload = not args.no_upload and (upload_due or stop or manual)
                checkpoint(
                    paths, data, clock, index, model, ema, optimizer, statistics, upload, not smoke
                )
                if not rank and manual:
                    write_json(
                        paths.root / "manual_checkpoint.json",
                        dict(stem=f"checkpoint_{clock.step:09d}"),
                    )
                    (paths.control / "checkpoint").unlink(missing_ok=True)
            distributed.barrier()
            save_due, upload_due, hour = False, False, 0
        if stop:
            if not rank:
                if complete:
                    paths.training_done.touch()
                status(paths, clock, "completed" if complete else "stopped")
                print("training exit", clock, flush=True)
            break
        if pause or missing:
            if not rank:
                if entering or (missing and not waiting):
                    print("paused" if pause else "waiting for producer", clock, flush=True)
                status(paths, clock, "paused" if pause else "waiting_for_data")
            paused = bool(pause)
            waiting = bool(missing)
            time.sleep(1)
            continue
        if (paused or waiting or save or checks) and not rank:
            status(paths, clock, "training")
        paused = waiting = False
        started = time.monotonic()
        batch = stream.take(accumulation)
        metrics.host += time.monotonic() - started
        for group in optimizer.param_groups:
            group["lr"] = rate
        tokens = torch.tensor(
            sum(row.tokens for row, _ in batch), device="cuda", dtype=torch.float32
        )
        distributed.all_reduce(tokens)
        for offset, (row, pair) in enumerate(batch):
            model.checkpointed_blocks = activation_checkpoints(index, row.tokens)
            with wrapper.no_sync() if offset + 1 < accumulation else nullcontext():
                loss, frame = flow(wrapper, *standardized(pair, statistics))
                (loss * (row.tokens * world / tokens)).backward()
            metrics.record(row, frame, model.checkpointed_blocks)
        norm = update(model, ema, optimizer)
        metrics.norms.append(norm.detach())
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        sync = torch.stack(
            (norm.detach().double(), torch.tensor(elapsed, device="cuda", dtype=torch.float64))
        )
        distributed.all_reduce(sync, op=distributed.ReduceOp.MAX)
        norm_value, elapsed = sync.tolist()
        if not torch.isfinite(norm).item() or not norm_value < float("inf"):
            raise FloatingPointError(f"Nonfinite gradient at {clock.step}")
        before = clock.seconds
        clock.seconds += elapsed
        clock.images += world * accumulation
        clock.tokens += int(tokens.item())
        clock.step += 1
        save_due, upload_due, hour = milestones(before, clock.seconds)
        if (
            clock.step == 1
            or training_schedule(clock.seconds)[0] != accumulation
            or clock.step - metrics.first_step >= 50
            or clock.seconds - metrics.since >= 30
        ):
            metrics.log(clock, accumulation, rate)
        if rank == 0 and not smoke and clock.images % (WINDOW * REUSE) < world * accumulation:
            publish_cursor(data, paths, clock)
    metrics.close()
    stream.close()
    distributed.destroy_process_group()


if __name__ == "__main__":
    main()
