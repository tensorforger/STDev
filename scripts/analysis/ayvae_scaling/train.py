"""Single-GPU timed trials. The first quarter fixes the training pool for three shuffled passes."""

import argparse
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as distributed
from safetensors.torch import load_file, save_file

from stdev.paths import DEV_DIRECTORY
from stdev.pipelines.ayvae.cache import Row, read, read_rows, shuffled, standardized, write_rows
from stdev.pipelines.ayvae.scaling import (
    DATA,
    ROOT,
    build,
    checkpoint_count,
    fake,
    objective,
    prepare,
    schedule,
    update,
)

MILESTONES = (180, 300, 450, 600, 900, 1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300, 3600)


def save_snapshot(model: torch.nn.Module, path: Path) -> None:
    """Preserve raw FP32 weights for paired held-out comparisons."""
    temporary = path.with_suffix(".tmp")
    save_file(
        {key: value.cpu().contiguous() for key, value in model.state_dict().items()}, temporary
    )
    temporary.replace(path)


class Stream:
    """Deterministic prefetch across shuffled epochs without skipping or repeating rows."""

    def __init__(self, rows: list[Row], pool: ThreadPoolExecutor, position: int) -> None:
        self.pool = pool
        self.rows = rows
        self.pending = deque()
        self.reset(position)

    def reset(self, position: int) -> None:
        self.pending.clear()
        self.position = position
        self.epoch = -1
        for _ in range(24):
            self.enqueue()

    def enqueue(self) -> None:
        epoch, index = divmod(self.position, len(self.rows))
        if epoch != self.epoch:
            self.current = shuffled(self.rows, epoch) if epoch else self.rows
            self.epoch = epoch
        row = self.current[index]
        self.pending.append((row, self.pool.submit(read, row)))
        self.position += 1

    def batch(self, count: int) -> list:
        result = []
        for _ in range(count):
            row, future = self.pending.popleft()
            self.enqueue()
            result.append((row.tokens, future.result()))
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--label", default="test")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    index = args.index
    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        distributed.init_process_group("gloo", timeout=timedelta(minutes=45))
    root = (DEV_DIRECTORY / args.label if args.smoke else ROOT) / str(index)
    root.mkdir(exist_ok=True, parents=True)
    (root / "control").mkdir(exist_ok=True)
    path = root / "state.pt"
    if path.exists() and not args.resume:
        raise FileExistsError(path)
    stats = load_file(
        DEV_DIRECTORY / "test.safetensors" if args.smoke else DATA / "stats.safetensors",
        device="cuda",
    )
    rows = read_rows(DATA / "records_0.jsonl" if args.smoke else DATA / f"pool_{index}.jsonl")
    if args.smoke:
        rows = shuffled(rows, 0)
    elapsed = 0.0
    step = samples = tokens = 0
    fixed = False
    model, ema, optimizer = build(
        index, tuple((stats["residual"] / stats["scale"]).flatten().tolist())
    )
    if args.resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        ema.ema_model.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step, samples, tokens, elapsed, fixed = state["clock"]
        ema.updates = step
        rng = state["rng"]
        if fixed:
            rows = rows[: state["unique"]]
        del state
    with ThreadPoolExecutor(3) as pool:
        stream = Stream(rows, pool, samples)
        start = time.monotonic()
        prepare(model)
        print("compiled", time.monotonic() - start, flush=True)
        if not args.smoke:
            geometry = sorted(
                {(row.height, row.width) for row in rows}, key=lambda pair: pair[0] * pair[1]
            )
            for height, width in geometry:
                model.checkpointed_blocks = checkpoint_count(index, height * width // 64)
                fake(model, height, width).backward()
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            print("warmed", len(geometry), time.monotonic() - start, flush=True)
            if distributed.is_initialized():
                distributed.barrier()
                distributed.destroy_process_group()
        if args.resume:
            torch.cuda.set_rng_state(rng)
        else:
            torch.cuda.manual_seed(287)
        history = (root / "curve.jsonl").open("a", buffering=1)
        milestones = deque(value for value in MILESTONES if value > elapsed)
        total_loss = torch.zeros((), device="cuda")
        last_tokens = tokens
        last_samples = samples
        last_time = elapsed
        times = []
        wait = 0.0
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic() - elapsed
        print("training start", time.time(), flush=True)
        while elapsed < 3600:
            batch, rate = schedule(elapsed / 3600)
            if args.smoke:
                rate = 8e-4 * min(1.0, (step + 1) / 80)
            for group in optimizer.param_groups:
                group["lr"] = rate
            before = time.monotonic()
            items = stream.batch(batch)
            wait += time.monotonic() - before
            size = sum(item[0] for item in items)
            for length, pair in items:
                model.checkpointed_blocks = checkpoint_count(index, length)
                loss = objective(model, *standardized(pair, stats))
                (loss * (length / size)).backward()
                total_loss += loss.detach() * length
            norm = update(model, ema, optimizer)
            torch.cuda.synchronize()
            times.append(time.monotonic() - before)
            elapsed = time.monotonic() - start
            step += 1
            tokens += size
            samples += batch
            if not fixed and elapsed >= 900 and not args.smoke:
                rows = rows[:samples]
                fixed = True
                stream.rows = rows
                stream.reset(samples)
                write_rows(root / "subset.jsonl", rows)
            snapshot = bool(milestones and elapsed >= milestones[0] and not args.smoke)
            stop = (root / "control" / "stop").exists()
            done = stop or elapsed >= 3600 or (args.smoke and step >= args.smoke)
            if elapsed - last_time >= 30 or step % 50 == 0 or snapshot or done or step == 1:
                interval = elapsed - last_time
                metrics = dict(
                    step=step,
                    seconds=elapsed,
                    images=samples,
                    tokens=tokens,
                    unique=min(samples, len(rows)),
                    rate=rate,
                    loss=total_loss.item() / (tokens - last_tokens),
                    norm=norm.item(),
                    images_s=(samples - last_samples) / interval,
                    tokens_s=(tokens - last_tokens) / interval,
                    peak=torch.cuda.max_memory_allocated() / 2**30,
                    wait=wait / interval,
                    max_step=max(times),
                )
                if not math.isfinite(metrics["loss"] + metrics["norm"]):
                    raise RuntimeError(metrics)
                print(json.dumps(metrics), flush=True)
                if snapshot:
                    metrics["snapshot"] = milestones[0]
                history.write(json.dumps(metrics) + "\n")
                last_time, last_samples, last_tokens = elapsed, samples, tokens
                total_loss.zero_()
                times.clear()
                wait = 0.0
            if snapshot or done:
                pause = time.monotonic()
                if snapshot:
                    at = milestones.popleft()
                    save_snapshot(model, root / f"raw_{at}.safetensors")
                if done or (snapshot and at % 900 == 0):
                    torch.save(
                        dict(
                            model=model.state_dict(),
                            ema=ema.ema_model.state_dict(),
                            optimizer=optimizer.state_dict(),
                            rng=torch.cuda.get_rng_state(),
                            clock=(step, samples, tokens, elapsed, fixed),
                            unique=len(rows),
                        ),
                        root / "temp.pt",
                    )
                    (root / "temp.pt").replace(path)
                start += time.monotonic() - pause
            if done:
                break
        history.close()
        if elapsed >= 3600:
            (root / "training_done").touch()


if __name__ == "__main__":
    main()
