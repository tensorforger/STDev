"""Fit an H3 video reflow student to online, fixed-noise teacher pairs on one GPU."""

import argparse
import json
import random
import time
from collections import Counter

import torch
from safetensors.torch import load_file
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import PAIR_CACHE_DIRECTORY
from stdev.pipelines.flux2.distill.config import (
    ADAM_BETAS,
    DECAY_FRACTION,
    EMA_DECAY,
    GRADIENT_CLIP_NORM,
    LEARNING_RATE,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from stdev.pipelines.h3_video.distill.student import RUN_NAME, TEACHER, from_final_raw
from stdev.pipelines.h3_video.model import (
    UPSCALE_MODES,
    H3VideoUpscalerTransformer,
    upscale_mode_index,
)
from stdev.pipelines.h3_video.pretrain.trainer import TrainingState, save_checkpoint, save_snapshot
from stdev.storage.checkpoints import latest_checkpoint, start_checkpoint_upload
from stdev.training.run_paths import training_run_paths

ACCUMULATION = 4
SAVE_SECONDS = 600


def draw_reflow_sigma(generator: random.Random) -> float:
    """Half pure noise; otherwise sample an interior node of an equally likely 2-, 3-, or 4-step grid."""
    if generator.random() < 0.5:
        return 1.0
    steps = generator.randint(2, 4)
    return generator.randrange(1, steps) / steps


def pair_loss(
    model: H3VideoUpscalerTransformer,
    pair: dict[str, torch.Tensor],
    device: torch.device,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Scalar valid-token velocity MSE, using a source [1,24,t,h,w] and normalized endpoint [1,24,T,H,W]."""
    source = pair["source"].to(device)
    residual = pair["residual"].to(device).float()
    noise = torch.randn(
        residual.shape,
        device=device,
        generator=torch.Generator(device=device).manual_seed(pair["seed"].item()),
    )
    samples = noise if sigma == 1.0 else torch.lerp(residual, noise, sigma)
    hff = pair["hff"].to(device)
    valid = pair["valid"].to(device)[:, None, None]
    guidance = pair["guidance"].to(device)
    tokens = residual[0, 0].numel()
    model.checkpointed_blocks = (
        0 if tokens <= 8192 else model.config.depth // 2 if tokens <= 16384 else model.config.depth
    )
    with torch.autocast("cuda", torch.bfloat16):
        predicted = model(
            samples.bfloat16(),
            torch.full_like(hff, sigma),
            source.bfloat16(),
            hff.nan_to_num(),
            hff.isfinite(),
            guidance,
        )
    error = (predicted.float() - (noise - residual)).square()
    return (error * valid).sum() / (valid.sum() * residual.shape[1] * residual.shape[2])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--multistep",
        action="store_true",
        help="Train one reflow student for 1 to 4 uniform Euler steps.",
    )
    parser.add_argument("--run-name", default=RUN_NAME)
    parser.add_argument("--prefill-seconds", type=float, default=600)
    parser.add_argument("--training-seconds", type=float, default=1800)
    args = parser.parse_args()
    if args.prefill_seconds < 0 or args.training_seconds <= 0:
        parser.error("Invalid duration")
    paths = training_run_paths(args.run_name)
    paths.create()
    if paths.training_done.exists():
        raise FileExistsError(paths.training_done)
    directory = PAIR_CACHE_DIRECTORY / args.run_name
    device = torch.device("cuda")
    torch.manual_seed(6571)
    model = from_final_raw(True, device, multistep=args.multistep).train()
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=LEARNING_RATE, betas=ADAM_BETAS, weight_decay=WEIGHT_DECAY, fused=True
    )
    state = TrainingState()
    ema = [p.detach().clone() for p in parameters]
    checkpoint = latest_checkpoint(paths.checkpoints)
    if checkpoint:
        saved = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=True)
        if saved["architecture"] != type(model).__name__:
            raise ValueError(checkpoint)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        ema = [p.to(device) for p in saved["ema"]]
        state.load_dict(saved["state"])
        del saved
    marker = paths.root / "first_pair.json"
    while not marker.exists():
        if paths.stop_request.exists():
            return
        time.sleep(0.5)
    first_pair = json.loads(marker.read_text())["time"]
    while (remaining := first_pair + args.prefill_seconds - time.time()) > 0:
        if paths.stop_request.exists():
            return
        time.sleep(min(remaining, 2))
    writer = SummaryWriter(str(paths.tensorboard))
    files = sorted(directory.glob("pair_*.safetensors"))
    if not files:
        raise RuntimeError("Empty teacher pair cache at start")
    config = {
        "teacher": str(TEACHER),
        "teacher_weights": "raw",
        "student_init": "raw",
        "teacher_steps": 30,
        "teacher_shift": 2.0,
        "student_steps": [1, 2, 3, 4] if args.multistep else 1,
        "student_shift": 1.0,
        "timestep_distribution": "50% sigma=1, 50% uniform over N=2,3,4 then uniform interior node"
        if args.multistep
        else "sigma=1",
        "generator_gpu": 1,
        "trainer_gpu": 0,
        "prefill_seconds": args.prefill_seconds,
        "budget_seconds": args.training_seconds,
        "learning_rate": LEARNING_RATE,
        "accumulation": ACCUMULATION,
        "prefill_pairs": len(files),
        "first_pair_time": first_pair,
        "training_started": time.time(),
    }
    if not paths.warmup_done.exists():
        paths.warmup_done.write_text(json.dumps(config, indent=2))
    print(
        f"Training from step {state.step} with {len(files)} pairs after {time.time() - first_pair:.1f}s of prefill",
        flush=True,
    )
    session_start = time.perf_counter()
    previous_seconds = state.training_seconds
    next_save = (int(previous_seconds // SAVE_SECONDS) + 1) * SAVE_SECONDS
    next_refresh = 0.0
    mode_counts = Counter(getattr(state, "mode_counts", {}))
    length_counts = Counter(getattr(state, "length_counts", {}))
    shape_counts = Counter(getattr(state, "shape_counts", {}))
    variant_counts = Counter(getattr(state, "variant_counts", {}))
    sigma_counts = Counter(getattr(state, "sigma_counts", {}))
    interval_loss = 0.0
    interval_steps = 0
    while state.training_seconds < args.training_seconds and not paths.stop_request.exists():
        now = time.perf_counter()
        if now >= next_refresh:
            files = sorted(directory.glob("pair_*.safetensors"))
            next_refresh = now + 5
        generator = random.Random(56191 + state.step)
        warm = min(1.0, (state.step + 1) / WARMUP_STEPS)
        decay = min(1.0, (1.0 - state.training_seconds / args.training_seconds) / DECAY_FRACTION)
        optimizer.param_groups[0]["lr"] = LEARNING_RATE * warm * decay
        step_loss = torch.zeros((), device=device)
        timestep_generator = random.Random(103891 + state.step)
        for path in generator.choices(files, k=ACCUMULATION):
            pair = load_file(path)
            sigma = draw_reflow_sigma(timestep_generator) if args.multistep else 1.0
            sigma_counts[f"{sigma:.6g}"] += 1
            loss = pair_loss(model, pair, device, sigma)
            (loss / ACCUMULATION).backward()
            step_loss += loss.detach() / ACCUMULATION
            target = pair["residual"]
            mode_counts[UPSCALE_MODES[upscale_mode_index(pair["source"].shape, target.shape)]] += 1
            length_counts[str(target.shape[2])] += 1
            shape_counts[f"{16 * target.shape[-2]}x{16 * target.shape[-1]}"] += 1
            variant_counts[str(pair["variant"].item())] += 1
            state.samples_seen += 1
            state.tokens_seen += target[0, 0].numel()
        norm = torch.nn.utils.clip_grad_norm_(
            parameters, GRADIENT_CLIP_NORM, error_if_nonfinite=True
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch._foreach_lerp_(ema, [p.detach() for p in parameters], 1 - EMA_DECAY)
        interval_loss += step_loss.item()
        interval_steps += 1
        state.step += 1
        state.ema_updates += 1
        state.training_seconds = previous_seconds + time.perf_counter() - session_start
        if state.step == 1 or state.step % 25 == 0:
            avg_loss = interval_loss / interval_steps
            for name, value in {
                "loss": avg_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "grad_norm": norm.item(),
                "samples": state.samples_seen,
                "pairs_available": len(files),
            }.items():
                writer.add_scalar(f"train/{name}", value, state.step)
            print(
                f"step {state.step} loss {avg_loss:.5f}, {state.training_seconds:.1f}s; {len(files)} pairs, "
                f"{state.samples_seen} draws, modes {dict(mode_counts)}",
                flush=True,
            )
            interval_loss, interval_steps = 0.0, 0
        if (
            state.training_seconds >= next_save
            and state.training_seconds < args.training_seconds - 10
        ):
            state.mode_counts, state.length_counts = dict(mode_counts), dict(length_counts)
            state.shape_counts, state.variant_counts = dict(shape_counts), dict(variant_counts)
            state.sigma_counts = dict(sigma_counts)
            save_checkpoint(paths, model, optimizer, ema, state, "s259m")
            save_snapshot(paths, model, ema, state, "scheduled", "s259m")
            next_save += SAVE_SECONDS

    state.mode_counts, state.length_counts = dict(mode_counts), dict(length_counts)
    state.shape_counts, state.variant_counts = dict(shape_counts), dict(variant_counts)
    state.sigma_counts = dict(sigma_counts)
    final = state.training_seconds >= args.training_seconds
    checkpoint = save_checkpoint(paths, model, optimizer, ema, state, "s259m")
    save_snapshot(paths, model, ema, state, "final" if final else "interrupted", "s259m")
    writer.close()
    if final:
        paths.training_done.write_text(json.dumps(state.to_dict(), indent=2))
        print(f"Finished step {state.step} at {state.training_seconds:.1f}s", flush=True)
        start_checkpoint_upload(checkpoint, args.run_name).join()


if __name__ == "__main__":
    main()
