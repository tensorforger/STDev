"""Single-rank synthetic AR11 memory and training speed probe, one static shape per process."""

import argparse
import sys
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from stdev.paths import EXPORTS_DIRECTORY
from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE

sys.path.insert(0, str(Path(__file__).parent))
from sizing import CANDIDATES, run_module


def pretrain(args: argparse.Namespace) -> None:
    if (
        min(args.blocks) < 0
        or max(args.blocks) > {"501": 24, "192": 18, "tiny": 2}[args.size]
        or args.shape % 64
        or min(args.shape, args.steps, args.batch) < 1
    ):
        raise ValueError(
            "Check block counts and use positive dimensions with sides divisible by 64"
        )
    torch.manual_seed(11)
    geometry = {"501": CANDIDATES[100], "192": (18, 768, 512, 512), "tiny": (2, 128, 64, 64)}
    model = run_module("0029").Network(*geometry[args.size]).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, betas=(0.9, 0.95), fused=True)
    average = [p.detach().clone() for p in model.parameters()]
    print(
        torch.__version__,
        torch.cuda.get_device_name(),
        sum(p.numel() for p in model.parameters()),
        args,
    )
    if args.compile:
        for block in model.blocks:
            block.forward = torch.compile(block.forward, dynamic=False)
    forwards = [block.forward for block in model.blocks]
    source = torch.randn(args.batch, 32, args.shape // 16, args.shape // 16, device="cuda")
    base = torch.randn(args.batch, 32, args.shape // 8, args.shape // 8, device="cuda")
    clean = torch.randn_like(base)

    def step() -> float:
        optimizer.zero_grad(set_to_none=True)
        noise = torch.randn_like(clean)
        times = torch.randn(len(clean), device="cuda").sigmoid()
        noisy = clean.lerp(noise, times[:, None, None, None])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predicted = model.velocity(noisy, times, model.source_encoder(source), base)
        loss = torch.nn.functional.mse_loss(predicted.float(), noise - clean)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(average, list(model.parameters()), 0.0001)
        return loss.item()

    for count in args.blocks:
        for index, (block, forward) in enumerate(zip(model.blocks, forwards)):
            block.forward = (
                partial(checkpoint, forward, use_reentrant=False, preserve_rng_state=False)
                if index < count
                else forward
            )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            step()
        start = time.perf_counter()
        for _ in range(args.steps):
            loss = step()
        duration = (time.perf_counter() - start) / args.steps
        print(
            "blocks",
            count,
            "loss",
            loss,
            "s",
            duration,
            "units/s",
            args.batch * (args.shape / 1024) ** 2 / duration,
            "peak GiB",
            torch.cuda.max_memory_allocated() / 2**30,
            "reserved",
            torch.cuda.max_memory_reserved() / 2**30,
        )


def frozen(
    network: torch.nn.Module,
    source: torch.Tensor,
    base: torch.Tensor,
    samples: torch.Tensor,
    times: torch.Tensor,
) -> torch.Tensor:
    """Synthetic [B,32,64,64] source, [B,32,128,128] base and samples, [B] times to FP32 velocity matching samples."""
    features = network.source_encoder(source.bfloat16())
    return network.velocity(samples.bfloat16(), times, features, base.bfloat16()).float()


def profile_students() -> None:
    torch.manual_seed(11)
    experiment = run_module("0053")
    experiment.SIZES = CANDIDATES
    students = torch.nn.ModuleDict({str(key): experiment.network_at(key) for key in (20, 5)}).cuda()
    paired = partial(frozen, experiment.network_at(100).bfloat16().cuda().requires_grad_(False))
    torch.nn.init.normal_(paired.args[0].output.weight, std=0.01)
    source = torch.randn(1, 32, 64, 64, device="cuda")
    base = torch.randn(1, 32, 128, 128, device="cuda")
    random = torch.Generator(device="cuda").manual_seed(12)
    real = None
    auxiliary = {}
    for stage in ("paired", "dmd"):
        if stage == "dmd":
            real = partial(
                frozen, experiment.network_at(100).bfloat16().cuda().requires_grad_(False)
            )
            for key in students:
                score = experiment.Auxiliary.__new__(experiment.Auxiliary)
                score.model = experiment.network_at(100).cuda()
                for block in score.model.blocks:
                    block.forward = partial(
                        checkpoint, block.forward, use_reentrant=False, preserve_rng_state=False
                    )
                score.optimizer = torch.optim.AdamW(score.model.parameters(), lr=0.0001, fused=True)
                auxiliary[key] = score
        optimizer = torch.optim.AdamW(students.parameters(), lr=0.0001, fused=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for index in range(6):
            if index == 2:
                torch.cuda.synchronize()
                start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            statistics = experiment.backward(
                students, paired, real, auxiliary, source, base, torch.randn_like(base), random
            )
            optimizer.step()
        torch.cuda.synchronize()
        print(
            stage,
            statistics,
            "s",
            (time.perf_counter() - start) / 4,
            "peak",
            torch.cuda.max_memory_allocated() / 2**30,
            "reserved",
            torch.cuda.max_memory_reserved() / 2**30,
        )


@torch.inference_mode()
def profile_encoder() -> None:
    encoder = SteppeRGBAVAE(
        EXPORTS_DIRECTORY / "steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors"
    ).model.rgb
    for side in (1024, 2048):
        images = [
            torch.rand(1, 3, size, size, device="cuda").contiguous(
                memory_format=torch.channels_last
            )
            for size in (side // 2, side)
        ]
        for index in range(13):
            if index == 3:
                torch.cuda.synchronize()
                start = time.perf_counter()
            for image in images:
                encoder.encode(image)
        torch.cuda.synchronize()
        print(side, "units/s", 10 * (side / 1024) ** 2 / (time.perf_counter() - start))


@torch.inference_mode()
def profile_teacher() -> None:
    experiment = run_module("0029")
    teacher = experiment.Network(*CANDIDATES[100]).bfloat16().cuda().eval()
    torch.nn.init.normal_(teacher.output.weight, std=0.01)
    for batch in (1, 4):
        source = torch.randn(batch, 32, 64, 64, device="cuda", dtype=torch.bfloat16)
        base = torch.randn(batch, 32, 128, 128, device="cuda", dtype=torch.bfloat16)
        times = torch.linspace(1, 0, 9, device="cuda")
        times = 2 * times / (1 + times)
        torch.cuda.reset_peak_memory_stats()
        for index in range(6):
            if index == 2:
                torch.cuda.synchronize()
                start = time.perf_counter()
            features = teacher.source_encoder(source)
            noisy = torch.randn_like(base)
            for step in range(8):
                velocity = teacher.velocity(noisy, times[step].expand(batch), features, base)
                noisy = noisy + velocity * (times[step + 1] - times[step])
        torch.cuda.synchronize()
        print(
            batch,
            "pairs/s",
            4 * batch / (time.perf_counter() - start),
            "peak",
            torch.cuda.max_memory_allocated() / 2**30,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--size", choices=["501", "192", "tiny"], default="501")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--blocks", nargs="+", type=int, default=None)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("stage", choices=["pretrain", "students", "encoder", "rf"])
    args = parser.parse_args()
    if args.stage == "pretrain":
        if args.blocks is None:
            args.blocks = [{"501": 24, "192": 18, "tiny": 2}[args.size]]
        pretrain(args)
    else:
        {"students": profile_students, "encoder": profile_encoder, "rf": profile_teacher}[
            args.stage
        ]()


if __name__ == "__main__":
    main()
