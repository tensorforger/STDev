"""Paired DMD on compact AyVAE students. Each rank is an independent trial on identical draws."""

import argparse
import json
import os
import random
import time
from collections import Counter
from datetime import timedelta

import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.utils.tensorboard import SummaryWriter

from stdev.pipelines.ayvae.cache import Row, read_rows
from stdev.pipelines.ayvae.compact import run, student_config
from stdev.pipelines.ayvae.finetuning import PARENT, STEP
from stdev.pipelines.ayvae.model import AyUpscaler
from stdev.pipelines.ayvae.pretrain.config import BASE_MODEL, TEACHER_HASH, read_json, write_json
from stdev.pipelines.ayvae.pretrain.state import Clock, snapshot
from stdev.pipelines.ayvae.rf import ROOT, GuidedAyUpscaler, initial
from stdev.pipelines.ayvae.scaling import config
from stdev.training.ema import ModelEMA
from stdev.training.run_paths import training_run_paths

TRIALS = (("paired", 0.0), ("half", 0.5), ("equal", 1.0), ("double", 2.0))
BATCH = 2


def inputs(row: Row, seed: int, stats: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """FP32 [1,48,1,1] stats to source [1,48,H/2,W/2], noise and endpoint [1,48,H,W], HFF, mask and CFG [1]."""
    pair = load_file(ROOT / (row.digest + ".safetensors"))
    noise = initial(row)
    randomizer = random.Random(seed)
    h, w = noise.shape[-2:]
    y = randomizer.randrange(max(0, (h - 128) // 8) + 1) * 8
    x = randomizer.randrange(max(0, (w - 128) // 8) + 1) * 8
    source = pair["source"][:, :, y // 2 : y // 2 + 64, x // 2 : x // 2 + 64].cuda().float()
    endpoint = pair["endpoint"][:, :, y : y + 128, x : x + 128].cuda().float()
    hff, mask, guidance = pair["condition"].cuda().view(3, 1).unbind()
    return (
        (source - stats["center"]) / stats["scale"],
        noise[:, :, y : y + 128, x : x + 128].contiguous(),
        endpoint,
        hff,
        mask.bool(),
        guidance,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seconds", type=float, default=2640.0)
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    dist.init_process_group("nccl", timeout=timedelta(minutes=8))
    rank = dist.get_rank()
    assert dist.get_world_size() == 8
    torch.cuda.set_device(rank)
    size = 100 if rank < 4 else 20
    name, coefficient = TRIALS[rank % 4]
    paths = training_run_paths(
        f"ayvae_dmd_{size}_{name}_{args.tag}" + ("_smoke" if args.smoke else "")
    )
    assert not (paths.snapshots / "final.safetensors").exists()
    paths.create()
    parent = training_run_paths(run(size, False))
    ckpt = parent.checkpoints / read_json(parent.root / "finished.json")["checkpoint"]
    saved = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)
    assert saved["teacher_sha256"] == TEACHER_HASH
    torch.manual_seed(713)
    scales = tuple(saved["model_config"]["residual_std"])
    student = GuidedAyUpscaler(student_config(size, scales))
    weights = "model" if size == 100 else "ema"
    student.load_state_dict(saved[weights])
    stats = {k: v.cuda() for k, v in saved["statistics"].items()}
    del saved
    student.to(device="cuda", memory_format=torch.channels_last)
    student.checkpointed_blocks = 12 if size == 100 else 0
    ema = ModelEMA(student, decay=0.97, warmup_updates=1)
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=5e-5, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    if coefficient:
        full = torch.load(
            PARENT.checkpoints / f"checkpoint_{STEP:09d}.pt",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        assert all(torch.equal(v.cpu(), full["statistics"][k]) for k, v in stats.items())
        frozen = AyUpscaler(config(BASE_MODEL, scales))
        frozen.load_state_dict(full["ema"])
        frozen.requires_grad_(False).eval().to(
            device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
        )
        fake = GuidedAyUpscaler(config(BASE_MODEL, scales))
        missing, unexpected = fake.load_state_dict(full["ema"], strict=False)
        assert (
            len(missing) == 4
            and not unexpected
            and all("guidance_projection" in k for k in missing)
        )
        del full
        fake.to(device="cuda", memory_format=torch.channels_last)
        fake.checkpointed_blocks = 24
        auxiliary = torch.optim.AdamW(
            fake.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
    rows = read_rows(ROOT / "rows.jsonl")
    rng = random.Random(131)
    rng.shuffle(rows)
    if args.smoke:
        rows.sort(key=lambda r: min(r.height, 1024) * min(r.width, 1024), reverse=True)
    generator = torch.Generator(device="cuda").manual_seed(131)
    clock = Clock()
    counts = Counter()
    writer = SummaryWriter(str(paths.tensorboard))
    dist.barrier(device_ids=[rank])
    start = time.monotonic()
    while True:
        rate = 5e-5 * min(1.0, (clock.step + 1) / 50.0, 2 * (1 - clock.seconds / args.seconds))
        optimizer.param_groups[0]["lr"] = rate
        record = torch.zeros(3, device="cuda")
        for i in range(BATCH):
            index = clock.images % len(rows)
            if index == 0 and clock.images:
                rng.shuffle(rows)
            row = rows[index]
            source, noise, paired, hff, mask, guidance = inputs(row, clock.images + 227, stats)
            counts[row.name] += 1
            clock.images += 1
            clock.tokens += noise.shape[-2] * noise.shape[-1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = (
                    noise
                    - student(noise, torch.ones_like(hff), source, hff, mask, guidance).float()
                )
            reference = prediction.detach()
            regression = (prediction - paired).square().mean()
            loss = 0.5 * regression
            record[0] += regression.detach() / BATCH
            if coefficient:
                sigma = torch.rand(1, generator=generator, device="cuda") * 0.96 + 0.02
                epsilon = torch.randn(reference.shape, generator=generator, device="cuda")
                current = reference.lerp(epsilon, sigma)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    estimate = fake(current, sigma, source, hff, mask, guidance).float()
                flow = (estimate - (epsilon - reference)).square().mean()
                (flow / BATCH).backward()
                with torch.no_grad():
                    y = current.bfloat16()
                    low = source.bfloat16()
                    real = frozen(y, sigma, low, hff, mask).float()
                    if guidance.item() != 1:
                        negative = frozen(
                            y, sigma, low, torch.zeros_like(hff), torch.zeros_like(mask)
                        ).float()
                        real = negative + guidance * (real - negative)
                    scale = (current - sigma * real - reference).abs().mean().clamp_min(1e-4)
                    direction = sigma * (real - estimate.detach()) / scale
                    record[1] += flow.detach() / BATCH
                    record[2] += direction.square().mean().sqrt() / BATCH
                loss = (
                    loss
                    + 0.5 * coefficient * (prediction - (reference - direction)).square().mean()
                )
            (loss / BATCH).backward()
        if coefficient:
            torch.nn.utils.clip_grad_norm_(fake.parameters(), 1.0, error_if_nonfinite=True)
            auxiliary.step()
            auxiliary.zero_grad(set_to_none=True)
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ema.update(student)
        torch.cuda.synchronize()
        elapsed = torch.tensor(time.monotonic() - start, device="cuda", dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        clock.seconds = elapsed.item()
        clock.step += 1
        paired_mse, score_loss, magnitude = record.tolist()
        metrics = dict(
            step=clock.step,
            seconds=clock.seconds,
            lr=rate,
            paired=paired_mse,
            score=score_loss,
            direction=magnitude,
            norm=norm.item(),
            peak=torch.cuda.max_memory_reserved() / 2**30,
        )
        with (paths.logs / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(metrics, allow_nan=False) + "\n")
        for key, value in metrics.items():
            writer.add_scalar("dmd/" + key, value, clock.step)
        done = clock.step >= 3 if args.smoke else clock.seconds >= args.seconds
        if clock.step == 1 or clock.step % 25 == 0 or done:
            print(paths.root.name, metrics, flush=True)
            write_json(paths.root / "status.json", metrics)
        if done:
            break
    writer.close()
    snap = snapshot(paths, clock, -size, student, ema, stats)
    os.link(snap, paths.snapshots / "final.safetensors")
    write_json(
        paths.root / "finished.json",
        dict(
            **metrics,
            counts=dict(counts),
            images=clock.images,
            tokens=clock.tokens,
            parent=parent.root.name,
            weights=weights,
            coefficient=coefficient,
        ),
    )
    dist.barrier(device_ids=[rank])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
