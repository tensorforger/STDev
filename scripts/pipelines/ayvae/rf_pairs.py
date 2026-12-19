"""Build the one-hour RF set with eight synchronized teacher replicas."""

import argparse
import os
import random
import time
from collections import Counter
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from stdev.pipelines.ayvae.cache import write_rows
from stdev.pipelines.ayvae.finetuning import batches
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor
from stdev.pipelines.ayvae.pretrain.config import write_json
from stdev.pipelines.ayvae.rf import ROOT, RUN, STEP, TEACHER_RUN, condition, initial
from stdev.pipelines.ayvae.sampling import sample
from stdev.training.run_paths import training_run_paths


@torch.inference_mode()
def generate(teacher: Predictor, block: list, rank: int, kind: str, guided: bool) -> None:
    directory, row = block[rank]
    dest = ROOT / (row.digest + ".safetensors")
    hff, guidance = condition(row, kind, guided)
    cond = torch.tensor([hff or 0.0, float(hff is not None), guidance], dtype=torch.float32)
    if dest.exists():
        existing = load_file(dest)
        if "condition" in existing:
            assert torch.equal(existing["condition"], cond)
            return
        assert kind == "null"
        tmp = dest.with_suffix(".tmp")
        save_file(dict(existing, condition=cond), tmp)
        os.replace(tmp, dest)
        return
    source = load_file(directory / dest.name)["source"]
    raw = source.cuda().float()
    stats = teacher.statistics
    noise = initial(row)
    high = sample(
        teacher.model,
        raw,
        stats,
        calls=6,
        hff_value=hff,
        guidance=guidance,
        shift=1.25,
        correction=0.55,
        initial_noise=lambda _: noise,
    )
    base = F.interpolate(
        (raw - stats["center"]) / stats["scale"],
        scale_factor=2,
        mode="bilinear",
        align_corners=False,
    )
    endpoint = ((high - base * stats["scale"] - stats["center"]) / stats["residual"]).half()
    assert endpoint.shape == noise.shape and endpoint.isfinite().all()
    temporary = dest.with_suffix(".tmp")
    save_file(
        dict(condition=cond, source=source.contiguous(), endpoint=endpoint.cpu().contiguous()),
        temporary,
    )
    os.replace(temporary, dest)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-seconds", type=float, default=0.0)
    args = parser.parse_args()
    dist.init_process_group("nccl", timeout=timedelta(minutes=8))
    rank = dist.get_rank()
    assert dist.get_world_size() == 8
    torch.cuda.set_device(rank)
    ROOT.mkdir(exist_ok=True, parents=True)
    assert not (ROOT / "complete.json").exists()
    paths = training_run_paths(RUN)
    paths.create()
    blocks = batches(231)
    teacher = Predictor(training_run_paths(TEACHER_RUN).snapshots / "final.safetensors", "ema")
    assert teacher.metadata["step"] == STEP
    dist.barrier(device_ids=[rank])
    start = time.monotonic() - args.prior_seconds
    rows = []
    tokens = 0
    rng = random.Random(55122)
    reserve = iter(blocks[:47])
    remaining = iter(blocks[47:])
    counts = Counter()
    for index in range(len(blocks) - 47):
        if index % 20 == 0:
            flags = [True] * 9 + [False] * 9
            rng.shuffle(flags)
            schedule = [("null", False)] * 2 + list(
                zip(["true"] * 9 + ["random"] * 9, flags, strict=True)
            )
            rng.shuffle(schedule)
        kind, guided = schedule[index % 20]
        block = next(reserve, None) if kind == "null" else None
        if block is None:
            block = next(remaining)
        generate(teacher, block, rank, kind, guided)
        counts[kind] += 8
        if guided:
            counts["guided"] += 8
        rows.extend(row for _, row in block)
        tokens += sum(row.tokens for _, row in block)
        elapsed = torch.tensor(time.monotonic() - start, device="cuda", dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        seconds = elapsed.item()
        record = dict(
            seconds=seconds,
            images=len(rows),
            tokens=tokens,
            tokens_s=tokens / seconds,
            teacher=TEACHER_RUN,
            step=STEP,
            weights="ema",
            calls=6,
            shift=1.25,
            correction=0.55,
            hff=dict(counts),
            guidance_range=[1.0, 2.0],
            seed="rf_v1:sha256",
            training_seconds=3600 - seconds,
        )
        if rank == 0 and (len(rows) % 200 == 0 or len(rows) == 8):
            print(record, flush=True)
            write_json(paths.root / "generation.json", record)
        if (
            (index % 20 == 19 and seconds + 4 * tokens / 202331.54 >= 3600)
            or tokens >= 157000000
            or seconds >= 1500
        ):
            break
    if rank == 0:
        assert len({row.digest for row in rows}) == len(rows)
        write_rows(ROOT / "rows.jsonl", rows)
        write_json(ROOT / "complete.json", record)
        write_json(paths.root / "generation.json", record)
        print("complete", record, flush=True)
    dist.barrier(device_ids=[rank])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
