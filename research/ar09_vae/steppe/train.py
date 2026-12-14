"""Train independent AR03 Steppe models with a shared clock, image order and noise stream."""

import argparse
import hashlib
import math
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as distributed
from safetensors.torch import save_file
from torch.nn import functional
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent))
from protocol import (
    ARCHITECTURE,
    CLOCK_INTERVAL,
    SMOKE_STEPS,
    TRAINING_SECONDS,
    Experiment,
    architecture,
    file_digest,
    scales,
    set_residual_scale,
    write_json,
)


def agree(record: dict) -> None:
    """Check that all ranks have exactly the same controls without sharing parameters or gradients."""
    if distributed.is_initialized():
        controls = [None] * distributed.get_world_size()
        distributed.all_gather_object(controls, record)
        if any(entry != record for entry in controls):
            raise RuntimeError(f"Unmatched training controls {controls}")


def elapsed(start: float) -> float:
    """Use one measured time for the learning rate, checkpoint schedule and stopping condition."""
    torch.cuda.synchronize()
    value = torch.tensor(time.monotonic() - start, dtype=torch.float64)
    if distributed.is_initialized():
        distributed.all_reduce(value, op=distributed.ReduceOp.MAX)
    return value.item()


def normalized_batch(
    array: np.ndarray, indices: np.ndarray, center: torch.Tensor, spread: torch.Tensor
) -> torch.Tensor:
    """Gather [B,32,H,W] fp16 training codes into normalized GPU float32 using [1,32,1,1] HR channel scales."""
    values = torch.from_numpy(array[indices]).pin_memory().to("cuda", non_blocking=True)
    return (values.float() - center) / spread


def digest_state(model: torch.nn.Module) -> str:
    """Fingerprint the initial parameters and persistent buffers before moving to the GPU."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.contiguous().numpy())
    return digest.hexdigest()


def train(experiment: Experiment) -> None:
    destination = experiment.output
    if not experiment.smoke and (destination / "model.safetensors").exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True, exist_ok=True)
    stats = experiment.statistics()
    target, source = experiment.maps(evaluation=False)
    center, spread, _ = scales(stats, "cuda")
    module, run = architecture()
    set_residual_scale(module, stats)
    torch.manual_seed(module.SEED)
    torch.backends.cudnn.benchmark = True
    torch._logging.set_logs(recompiles=True)
    model = module.build_model()
    count = sum(value.numel() for value in model.parameters())
    controls = dict(
        initial=digest_state(model),
        architecture=file_digest(ARCHITECTURE),
        train_names=stats["identity"]["train_names"],
        training_pixels=stats["training_pixels"],
        axis_names=stats["identity"]["axis_names"],
        seed=module.SEED,
        batch=module.BATCH_SIZE,
        parameters=count,
        smoke=experiment.smoke,
        training_seconds=TRAINING_SECONDS,
    )
    assert count == 47565288
    agree(controls)
    model.cuda().train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=module.LEARNING_RATE,
        betas=module.ADAM_BETAS,
        weight_decay=module.WEIGHT_DECAY,
        fused=True,
    )
    compile_start = time.monotonic()
    for layer in model.modules():
        if isinstance(layer, module.COMPILED_MODULE_TYPES):
            layer.compile(dynamic=False)
    run._compile_training_shapes(model)
    compile_seconds = time.monotonic() - compile_start
    print(f"{experiment.name} compiled training in {compile_seconds:.2f} s", flush=True)
    writer = SummaryWriter(str(destination / "tensorboard"))
    generator = np.random.default_rng(module.SEED)
    torch.cuda.manual_seed(module.SEED)
    draw_digest = hashlib.sha256()
    batch_digest = hashlib.sha256()
    fingerprints = []
    loss_total = torch.zeros((), device="cuda")
    max_norm = torch.zeros((), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    step = 0
    seconds = 0.0
    last_report = 0
    last_seconds = 0.0
    records = []
    snapshots = []
    next_snapshot = 1800
    agree(dict(ready=True))
    start = time.monotonic()
    while True:
        decay = min(1.0, max(0.0, 1.0 - seconds / TRAINING_SECONDS) / module.DECAY_FRACTION)
        warmup = min(1.0, (step + 1) / module.WARMUP_STEPS)
        rate = module.LEARNING_RATE * warmup * decay
        for group in optimizer.param_groups:
            group["lr"] = rate
        indices = generator.integers(0, experiment.samples, size=module.BATCH_SIZE)
        batch_digest.update(indices)
        high = normalized_batch(target, indices, center, spread)
        low = normalized_batch(source, indices, center, spread)
        flow_target = module.to_flow_space(high, low)
        noise = torch.randn_like(flow_target)
        sigmas = module.sample_training_sigmas(len(flow_target), "cuda")
        fingerprints.append(torch.cat([sigmas, noise[:, 0, 0, 0]]))
        blend = sigmas[:, None, None, None]
        samples = (1.0 - blend) * flow_target + blend * noise
        with torch.autocast("cuda", dtype=module.TRAINING_DTYPE):
            prediction = model(samples, sigmas, low)
        loss = functional.mse_loss(prediction.float(), noise - flow_target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), module.GRADIENT_CLIP_NORM)
        optimizer.step()
        loss_total += loss.detach()
        max_norm = torch.maximum(max_norm, norm.detach())
        step += 1
        if step % CLOCK_INTERVAL:
            continue
        seconds = elapsed(start)
        finished = step >= SMOKE_STEPS if experiment.smoke else seconds >= TRAINING_SECONDS
        if step % 200 == 0 or finished:
            mean_loss = loss_total.item() / (step - last_report)
            gradient_norm = max_norm.item()
            if not math.isfinite(mean_loss + gradient_norm):
                raise ValueError(f"{experiment.name} non-finite loss or gradient norm at {step}")
            rate_per_gpu = (step - last_report) * module.BATCH_SIZE / (seconds - last_seconds)
            record = dict(
                step=step,
                seconds=seconds,
                loss=mean_loss,
                gradient_norm=gradient_norm,
                learning_rate=rate,
                samples_per_second=rate_per_gpu,
                peak_memory_gb=torch.cuda.max_memory_allocated() / 2**30,
            )
            records.append(record)
            for key, value in record.items():
                if key != "step":
                    writer.add_scalar(f"train/{key}", value, step)
            print(
                f"{experiment.name} step {step}, {seconds:.1f} s, loss {mean_loss:.5f}, "
                f"{rate_per_gpu:.2f} pairs/s per GPU, {record['peak_memory_gb']:.2f} GiB",
                flush=True,
            )
            draw_digest.update(torch.stack(fingerprints).cpu().numpy())
            fingerprints.clear()
            last_report = step
            last_seconds = seconds
            loss_total.zero_()
            max_norm.zero_()
        if not experiment.smoke and seconds >= next_snapshot and next_snapshot < TRAINING_SECONDS:
            minute = next_snapshot // 60
            save_file(model.state_dict(), destination / f"minute_{minute:02d}.safetensors")
            snapshots.append(dict(minute=minute, step=step, seconds=seconds))
            next_snapshot += 1800
        if finished:
            break

    writer.close()
    controls.update(
        steps=step,
        seconds=seconds,
        images=step * module.BATCH_SIZE,
        indices=batch_digest.hexdigest(),
        draws=draw_digest.hexdigest(),
        snapshots=snapshots,
    )
    agree(controls)
    save_file(model.state_dict(), destination / "model.safetensors")
    write_json(
        destination / "train.json",
        dict(
            controls=controls,
            vae=stats["identity"],
            statistics=stats,
            history=records,
            compile_seconds=compile_seconds,
        ),
    )
    print(f"{experiment.name} finished {step} updates in {seconds:.2f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--rendezvous", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.world > 1:
        assert args.rendezvous is not None
        distributed.init_process_group(
            "gloo",
            init_method=args.rendezvous.resolve().as_uri(),
            rank=args.rank,
            world_size=args.world,
            timeout=timedelta(minutes=20),
        )
    try:
        train(Experiment(args.name, args.smoke))
    finally:
        if distributed.is_initialized():
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
