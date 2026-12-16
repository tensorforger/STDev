"""Measure an online pretrain's synchronized throughput, including the BF16 gradient exchange."""

import argparse
import json
import os
import random
import time
from contextlib import nullcontext

import torch
import torch.distributed as distributed
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel

from stdev.pipelines.ayvae.cache import read_rows
from stdev.pipelines.ayvae.scaling import (
    DATA,
    ROOT,
    build,
    checkpoint_count,
    objective,
    prepare,
    update,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    distributed.init_process_group("nccl", device_id=torch.device("cuda", rank))
    world = distributed.get_world_size()
    index = args.index
    rows = read_rows(DATA / ("records_0.jsonl" if args.dry else "calibration.jsonl"))
    rows.sort(key=lambda row: row.tokens)
    cases = []
    for bin_index in range(32):
        begin = bin_index * len(rows) // 32
        end = (bin_index + 1) * len(rows) // 32
        row = rows[begin + rank * (end - begin) // world]
        cases.append(row)
    model, ema, optimizer = build(index)
    prepare(model)
    wrapper = DistributedDataParallel(model, device_ids=[rank], gradient_as_bucket_view=True)
    wrapper.register_comm_hook(None, default_hooks.bf16_compress_hook)

    def iteration(indices: list[int]) -> int:
        lengths = [cases[i].tokens for i in indices]
        total = torch.tensor(sum(lengths), device="cuda", dtype=torch.float32)
        distributed.all_reduce(total)
        for offset, i in enumerate(indices):
            row = cases[i]
            model.checkpointed_blocks = checkpoint_count(index, row.tokens)
            source = torch.randn((1, 48, row.height // 16, row.width // 16), device="cuda")
            residual = torch.randn((1, 48, row.height // 8, row.width // 8), device="cuda")
            with wrapper.no_sync() if offset + 1 < len(indices) else nullcontext():
                loss = objective(wrapper, source, residual, torch.rand(1, device="cuda"))
                (loss * (row.tokens * world / total)).backward()
        update(model, ema, optimizer)
        return sum(lengths)

    if rank == 0:
        print("ready", index, len(cases), flush=True)
    for i in range(len(cases)):
        iteration([i])
    results = []
    for accumulation in (1, 2):
        torch.cuda.synchronize()
        distributed.barrier()
        start = time.monotonic()
        indices = list(range(len(cases)))
        random.Random(175).shuffle(indices)
        tokens = 0
        for step in range(args.steps):
            selected = [
                indices[(step * accumulation + i) % len(indices)] for i in range(accumulation)
            ]
            tokens += iteration(selected)
        torch.cuda.synchronize()
        distributed.barrier()
        seconds = time.monotonic() - start
        count = torch.tensor(tokens, dtype=torch.float64, device="cuda")
        distributed.all_reduce(count)
        peak = torch.tensor(torch.cuda.max_memory_allocated(), device="cuda", dtype=torch.int64)
        distributed.all_reduce(peak, op=distributed.ReduceOp.MAX)
        result = dict(
            index=index,
            ranks=world,
            accumulation=accumulation,
            seconds=seconds,
            updates=args.steps,
            tokens=count.item(),
            global_tokens_s=count.item() / seconds,
            peak=peak.item() / 2**30,
        )
        if rank == 0:
            print(result, flush=True)
            results.append(result)
    if rank == 0:
        ROOT.mkdir(exist_ok=True, parents=True)
        (ROOT / f"ddp_{world}_{index}.json").write_text(json.dumps(results, indent=2))
    distributed.destroy_process_group()


if __name__ == "__main__":
    main()
