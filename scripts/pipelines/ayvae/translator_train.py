"""Timed eight-card flow or guided student transfer with fixed validation noise."""

import argparse
import json
import os
import random
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel

from stdev.pipelines.ayvae.translator import ROOT, align, batch, initialize, pairs, restore, run
from stdev.training.ema import ModelEMA


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind")
    parser.add_argument("seconds", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--trial", choices=["warmflow", "warmreg", "randomflow", "randomreg"])
    args = parser.parse_args()
    if args.trial and (args.kind != "flow" or args.refine):
        parser.error("Choose flow without --refine for the compact experiment")
    regression = bool(args.trial and args.trial.endswith("reg"))
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    world = dist.get_world_size()
    if args.refine and args.kind != "flow":
        parser.error("--refine requires flow")
    label = "quality" if args.refine else args.kind
    if args.trial:
        label = "q012" + args.trial
    torch.manual_seed((9841 if args.refine else 451) + rank)
    folder = run(label + ("_smoke" if args.smoke else ""))
    folder.mkdir(parents=True, exist_ok=True)
    if not rank:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(folder / "tensorboard"))
    data = pairs(bool(args.trial))
    hffs = np.stack([np.load(ROOT / f"pairs{i}_hff.npy") for i in range(8)], 1).flatten()
    if args.trial:
        extra = np.stack([np.load(ROOT / f"extra{i}_hff.npy") for i in range(8)], 1).flatten()
        hffs = np.concatenate([hffs, extra])
        assert len(hffs) == 16512 and np.isfinite(hffs).all()
    flow = args.kind == "flow"
    if not flow:
        targets = np.load(ROOT / "targets.npy", mmap_mode="r")
        conditions = np.load(ROOT / "conditions.npy")
    stats = load_file(ROOT / "ridge.safetensors", device=f"cuda:{rank}")
    if args.trial:
        model = initialize(
            "compactwarm" if args.trial.startswith("warm") else "compactrandom", stats
        )
        if not rank:
            print(label, sum(p.numel() for p in model.parameters()), flush=True)
    elif args.refine:
        model, stats = restore(run("flow") / "final.safetensors")
        model.train()
    else:
        model = initialize(args.kind, stats)
    model.checkpointed_blocks = 13 if not args.trial and args.kind in ("flow", "rf") else 0
    wrapper = DistributedDataParallel(
        model, device_ids=[rank], gradient_as_bucket_view=True, broadcast_buffers=False
    )
    wrapper.register_comm_hook(None, default_hooks.bf16_compress_hook)
    ema = ModelEMA(model, decay=0.98, warmup_updates=10)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    size = {"flow": 1, "rf": 1, "100": 2, "20": 4}[args.kind]
    if args.trial:
        size = 2
    count = len(hffs) - 128 if flow else len(targets) - 128
    rng = random.Random(938 if args.refine else 361)
    order = []
    step = 0
    elapsed = 0.0
    best = []
    interval = 300 if flow else 120
    check = 0

    def loss(ids: list[int], validation: bool) -> torch.Tensor:
        """Return scalar FP32 mean velocity error for the indexed pairs."""
        source, target = batch(data, ids).chunk(2, 1)
        base = align(source, stats)
        one = torch.ones(len(ids), device="cuda")
        if flow:
            residual = ((target - stats["center"]) / stats["scale"] - base) / stats["std"]
            hff = torch.tensor(hffs[ids], device="cuda")
            mask = (
                torch.zeros_like(one, dtype=torch.bool)
                if validation
                else torch.rand_like(one) > 0.1
            )
            guidance = one
            if validation:
                sigma = torch.tensor(
                    [(0.125, 0.375, 0.625, 1.0)[i % 4] for i in ids], device="cuda"
                )
            else:
                sigma = torch.where(
                    torch.rand_like(one) < 0.15, one, torch.randn_like(one).sigmoid()
                )
        else:
            residual = torch.tensor(targets[ids], device="cuda").float()
            hff, flag, guidance = torch.tensor(conditions[ids], device="cuda").T
            mask = flag.bool()
            sigma = one
        noise = (
            torch.randn_like(base)
            if flow and not validation
            else torch.stack(
                [
                    torch.randn(
                        base.shape[1:],
                        device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(7361 + i),
                    )
                    for i in ids
                ]
            )
        )
        if regression:
            sigma = one
            noise = torch.zeros_like(base)
        noisy = residual.lerp(noise, sigma[:, None, None, None])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = (ema.ema_model if validation else wrapper)(
                noisy, sigma, source, base, hff, mask, guidance
            )
        return (prediction - (noise - residual)).square().mean()

    def record(**metrics: float) -> None:
        if rank == 0:
            line = json.dumps(dict(step=step, seconds=elapsed, **metrics))
            print(line, flush=True)
            with (folder / "curve.jsonl").open("a") as output:
                print(line, file=output)
            for name, value in metrics.items():
                writer.add_scalar(name, value, step)

    dist.barrier()
    start = time.monotonic()
    while True:
        if elapsed >= check or elapsed >= args.seconds:
            with torch.no_grad():
                score = sum(loss([i], True) for i in range(rank, 128, world)) / 128
                dist.all_reduce(score)
                assert torch.isfinite(score)
            best.append(min(best + [score.item()]))
            stop = elapsed >= args.seconds or (
                not args.trial and flow and elapsed >= 1500 and best[-1] >= best[-4] * 0.997
            )
            record(validation=score.item(), stop=int(stop))
            if not rank and step and not args.smoke:
                path = (
                    folder / "final.safetensors" if stop else ROOT / f"{label}_{check}.safetensors"
                )
                exports = [(path, ema.state_dict(), "ema")]
                if stop and flow:
                    exports.append((folder / "raw.safetensors", model.state_dict(), "raw"))
                for destination, weights, variant in exports:
                    state = {k: v.bfloat16().cpu() for k, v in weights.items()}
                    state.update({"stats." + k: v.cpu() for k, v in stats.items()})
                    info = dict(
                        config=asdict(model.config),
                        kind=args.kind,
                        step=step,
                        seconds=elapsed,
                        weights=variant,
                        stage=label,
                    )
                    save_file(state, destination, metadata={"translator": json.dumps(info)})
            if stop:
                break
            check += interval
        if len(order) < size * world:
            order = list(range(128, count + 128))
            rng.shuffle(order)
        ids = order[rank * size : (rank + 1) * size]
        del order[: size * world]
        step += 1
        rate = (0.0006 if flow else 0.0003) * min(
            1, step / (300 if flow else 50), 0.1 + 1.8 * (1 - elapsed / args.seconds)
        )
        if args.refine:
            rate = 0.0001 * min(1, step / 100, 0.1 + 1.35 * (1 - elapsed / args.seconds))
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        value = loss(ids, False)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        ema.update(model)
        clock = torch.tensor([time.monotonic() - start if not rank else 0.0], device="cuda")
        dist.broadcast(clock, 0)
        elapsed = clock.item()
        if step % 10 == 0 or step == 1:
            dist.all_reduce(value.detach())
            record(
                train=value.item() / world,
                lr=rate,
                grad=norm.item(),
                memory=torch.cuda.max_memory_allocated() / 2**30,
            )
    if not rank:
        writer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
