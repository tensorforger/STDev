"""Timed multi-resolution image to Ay compact flow refinement."""

import argparse
import json
import math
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
from torch.utils.tensorboard import SummaryWriter

from stdev.pipelines.ayvae.rgb_source import SHORT, SOURCES, pair_root
from stdev.pipelines.ayvae.translator import (
    MING_ROOT,
    QWEN_ROOT,
    ROOT,
    align,
    initialize,
    restore,
    run,
)
from stdev.training.ema import ModelEMA

CACHE = ROOT / "multi"


class MultiresPairs:
    """Shuffle whole batches with equal areas per rank and mix clean pilot crops."""

    def __init__(
        self, rank: int, stage: str | None = None, ming: bool = False, rgb: str | None = None
    ) -> None:
        cache = pair_root(rgb) if rgb else MING_ROOT if ming else QWEN_ROOT if stage else CACHE
        records = json.loads((cache / "plan.json").read_text())["records"]
        self.arrays = []
        self.hff = []
        self.batches = []
        for index, row in enumerate(records):
            if stage and index == len(records) - 1:
                break
            if stage == "square":
                continue
            name = cache / f"{index}_{rank}"
            values = np.load(str(name) + ".npy", mmap_mode="r")
            scores = np.load(str(name) + "_hff.npy")
            assert len(scores) == len(values) == len(row["files"]) // 8
            self.arrays.append(values)
            self.hff.append(scores)
            size = max(1, min(8, 2097152 // (row["h"] * row["w"])))
            while len(scores) % size:
                size -= 1
            self.batches.append(size)
        pilot = cache / f"{len(records) - 1}_{rank}" if stage else ROOT / f"pairs{rank}"
        self.validation = np.load(str(pilot) + ".npy", mmap_mode="r")
        end = len(self.validation) if stage == "square" else 528
        self.arrays.append(self.validation[16:end])
        self.hff.append(np.load(str(pilot) + "_hff.npy")[16:end])
        self.batches.append(2)
        self.epoch = -1
        self.length = sum(len(x) // n for x, n in zip(self.arrays, self.batches, strict=True))

    def get(self, step: int, smoke: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw codes [B,C,h,w] and measured HFF [B] in [0,1]."""
        epoch, index = divmod(step, self.length)
        if self.epoch != epoch:
            rng = random.Random(761 + epoch)
            self.order = []
            for i, (data, n) in enumerate(zip(self.arrays, self.batches, strict=True)):
                ids = list(range(len(data)))
                rng.shuffle(ids)
                self.order.extend((i, ids[j : j + n]) for j in range(0, len(data), n))
            rng.shuffle(self.order)
            self.epoch = epoch
        bucket, ids = self.order[index]
        if smoke:
            bucket = (len(self.arrays) - 2 - step) % len(self.arrays)
            ids = list(range(self.batches[bucket]))
        return torch.tensor(self.arrays[bucket][ids], device="cuda").float(), torch.tensor(
            self.hff[bucket][ids], device="cuda"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--qwen", choices=["square", "multi"])
    sources.add_argument("--ming", choices=["square", "multi"])
    sources.add_argument("--rgb", nargs=2, metavar=("SOURCE", "STAGE"))
    args = parser.parse_args()
    rgb = args.rgb[0] if args.rgb else None
    if rgb:
        assert rgb in SOURCES and args.rgb[1] in ("square", "multi")
    stage = args.rgb[1] if rgb else args.ming or args.qwen
    source_name = rgb or ("ming" if args.ming else "qwen")
    square = stage == "square"
    duration = 2700 if square else 4500 if stage else 3600
    if rgb in SHORT:
        duration //= 2
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    assert dist.get_world_size() == 8
    label = (source_name + "_square" if square else source_name) if stage else "production"
    folder = run(label + ("_smoke" if args.smoke else ""))
    storage = folder / "checkpoints"
    control = folder / "control"
    for path in (control, storage):
        path.mkdir(exist_ok=True, parents=True)
    if not rank:
        writer = SummaryWriter(str(folder / "tensorboard"))
    data = MultiresPairs(rank, stage, bool(args.ming), rgb)
    if square:
        torch.manual_seed(451 + rank)
        stats = load_file(
            (pair_root(rgb) if rgb else MING_ROOT if args.ming else QWEN_ROOT)
            / "ridge.safetensors",
            device=f"cuda:{rank}",
        )
        model = initialize(source_name, stats)
    else:
        model, stats = restore(
            run(source_name + "_square" if stage else "q012warmflow") / "final.safetensors"
        )
    if rank == 0:
        print(label, sum(p.numel() for p in model.parameters()), data.length, flush=True)
    model.train()
    wrapper = DistributedDataParallel(
        model, device_ids=[rank], gradient_as_bucket_view=True, broadcast_buffers=False
    )
    wrapper.register_comm_hook(None, default_hooks.bf16_compress_hook)
    ema = ModelEMA(model, decay=0.98 if square else 0.99, warmup_updates=10 if square else 0)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    step = images = pixels = 0
    elapsed = 0.0
    latest = storage / "latest.pt"
    if args.resume:
        state = torch.load(latest, weights_only=True, mmap=True, map_location="cpu")
        model.load_state_dict(state["raw"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step, elapsed, images, pixels = state["clock"]
        ema.updates = step
        del state
    elif latest.exists():
        raise FileExistsError(latest)

    def record(**values: float) -> None:
        if rank:
            return
        event = json.dumps(
            dict(step=step, seconds=elapsed, images=images, pixels=pixels, **values),
            allow_nan=False,
        )
        print(event, flush=True)
        with (folder / "curve.jsonl").open("a") as log:
            print(event, file=log)
        for key, value in values.items():
            writer.add_scalar(key, value, step)

    def loss(codes: torch.Tensor, hff: torch.Tensor, position: int | None = None) -> torch.Tensor:
        """Raw [B,C,h,w] pairs, measured HFF [B] in [0,1] to scalar velocity MSE."""
        if stage:
            width = codes.shape[1] - (32 if rgb else 48)
            source = torch.nn.functional.pixel_unshuffle(codes[:, :width], 2)
            target = codes[:, width:]
        else:
            source, target = codes.chunk(2, 1)
        base = align(source, stats)
        residual = ((target - stats["center"]) / stats["scale"] - base) / stats["std"]
        if position is None:
            mask = torch.rand_like(hff) > 0.1
            sigma = torch.where(torch.rand_like(hff) < 0.15, 1.0, torch.randn_like(hff).sigmoid())
            noise = torch.randn_like(base)
            net = wrapper
        else:
            mask = torch.zeros_like(hff, dtype=torch.bool)
            sigma = torch.full_like(hff, (0.125, 0.375, 0.625, 1.0)[position % 4])
            noise = torch.randn(
                base.shape,
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(7361 + position),
            )
            net = ema.ema_model
        noisy = residual.lerp(noise, sigma[:, None, None, None])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            velocity = net(noisy, sigma, source, base, hff, mask, torch.ones_like(hff))
        return (velocity - (noise - residual)).square().mean()

    @torch.no_grad()
    def validate() -> None:
        error = torch.zeros(2, device="cuda")
        for i in range(16):
            codes = torch.tensor(data.validation[i : i + 1], device="cuda").float()
            error[i % 2] += loss(codes, torch.zeros(1, device="cuda"), (8 * i + rank) % 128) / 64
        dist.all_reduce(error)
        record(
            validation=error.mean().item(),
            **(
                {"transparent": error[0].item(), "opaque": error[1].item()}
                if stage and not rgb
                else {}
            ),
        )

    def save(final: bool) -> None:
        if not rank:
            temp = storage / "pending.pt"
            torch.save(
                dict(
                    raw=model.state_dict(),
                    ema=ema.state_dict(),
                    optimizer=optimizer.state_dict(),
                    clock=(step, elapsed, images, pixels),
                    stats=stats,
                    config=asdict(model.config),
                ),
                temp,
            )
            temp.replace(latest)
            for variant, weights in [("ema", ema.state_dict()), ("raw", model.state_dict())]:
                if not final and variant == "raw":
                    continue
                path = (
                    folder / ("final.safetensors" if variant == "ema" else "raw.safetensors")
                    if final and not args.smoke
                    else storage / f"{step}_{variant}.safetensors"
                )
                state = {k: v.bfloat16().cpu() for k, v in weights.items()}
                state.update({"stats." + k: v.cpu() for k, v in stats.items()})
                info = dict(
                    config=asdict(model.config),
                    kind="flow",
                    step=step,
                    seconds=elapsed,
                    weights=variant,
                    stage=label,
                    images=images,
                    pixels=pixels,
                )
                save_file(state, path, metadata={"translator": json.dumps(info)})
            writer.flush()
        dist.barrier()

    if rgb and args.smoke and args.resume:
        with torch.no_grad():
            probe = torch.tensor(data.validation[:1], device="cuda").float()
            source = torch.nn.functional.pixel_unshuffle(probe[:, :-32], 2)
            base = align(source, stats)
            zero = torch.zeros(1, device="cuda")
            from stdev.pipelines.ayvae.translator import sample

            prediction = sample(
                ema.ema_model, source, base, torch.zeros_like(base), zero, zero.bool(), zero + 1, 2
            )
            assert prediction.shape == base.shape and prediction.isfinite().all()
    validate()
    dist.barrier()
    start = time.monotonic() - elapsed
    check = 300 * (int(elapsed // 300) + 1)
    while elapsed < duration:
        torch.cuda.manual_seed(178431 + 8 * step + rank)
        codes, hff = data.get(step, args.smoke)
        count, _, h, w = codes.shape
        tokens = count * h * w
        model.checkpointed_blocks = max(0, 16 - int(14 * 2**30 / (tokens * 576 * 70)))
        step += 1
        images += count * 8
        pixels += tokens * 64 * 8
        fraction = min(1.0, max(0.0, (elapsed / duration - 0.4) / 0.6))
        rate = (0.00001 + 0.00019 * 0.5 * (1 + math.cos(math.pi * fraction))) * min(1.0, step / 200)
        if square:
            rate = 0.0006 * min(1.0, step / 300, 0.1 + 1.8 * (1 - elapsed / duration))
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        value = loss(codes, hff)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        ema.update(model)
        clock = torch.tensor(
            [
                time.monotonic() - start,
                float((control / "stop").exists()),
                float((control / "pause").exists()),
                float((control / "checkpoint").exists()),
            ],
            device="cuda",
            dtype=torch.float64,
        )
        dist.broadcast(clock, 0)
        elapsed, stop, pause, request = clock.tolist()
        if step % 10 == 0 or step == 1 or args.smoke:
            dist.all_reduce(value.detach())
            record(
                train=value.item() / 8,
                lr=rate,
                grad=norm.item(),
                batch=count * 8,
                height=h * 8,
                width=w * 8,
                memory=torch.cuda.max_memory_allocated() / 2**30,
            )
        final = (
            elapsed >= duration
            or bool(stop)
            or (args.smoke and step >= (30 if args.resume else 28))
        )
        if elapsed >= check or final:
            validate()
        if final or request or pause or (elapsed >= check and check % 900 == 0):
            save(final)
            if not rank:
                (control / "checkpoint").unlink(missing_ok=True)
        if final:
            break
        if elapsed >= check:
            check += 300
        if pause:
            while (control / "pause").exists() and not (control / "stop").exists():
                time.sleep(1)
            dist.barrier()
            start = time.monotonic() - elapsed
    if not rank:
        writer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
