"""
Preflight step 2 (docs/compiled_training_preflight.md): peak training memory of one model size on one GPU per
gradient checkpointing setting over a token ladder, under trainer conditions: compiled blocks, AdamW state allocated
(one optimizer step before measuring), the fp32 EMA copy that rank 0 keeps, the DDP gradient buckets (grads are bucket
views: no extra copy), bf16 autocast. Proposes CHECKPOINTED_BLOCKS bounds = the largest micro-batch tokens per setting
whose peak stays below the GPU total minus --margin-gb (allocator fragmentation, NCCL buffers, rank 0 extras).

Usage: CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/pipelines/h3_video/tools/memory_thresholds.py --model-size s259m
    [--upscale-mode temporal]
The source shape follows the upscale mode (temporal: full size source through the eager source encoder, the largest
source); the thresholds must hold for every mode, so take the minimum over modes.
"""

import argparse
import json
import time

import torch

from stdev.pipelines.h3_video.model import (
    LATENT_CHANNELS,
    UPSCALE_MODES,
    H3VideoUpscalerTransformer,
    source_latent_frames_for,
)
from stdev.pipelines.h3_video.pretrain.config import (
    DYNAMO_CACHE_SIZE_LIMIT,
    MICRO_BATCH_TOKENS,
    MODEL_SIZES,
    RESIDUAL_MEAN,
    RESIDUAL_STD,
)

# (batch, target latent frames, height, width): worst-case-ish shapes per token count (73-frame windows first).
LADDER = (
    (1, 22, 16, 24),
    (1, 22, 24, 32),
    (1, 22, 32, 32),
    (2, 22, 24, 32),
    (2, 22, 32, 32),
    (3, 22, 32, 32),
    (1, 22, 48, 64),
    (1, 12, 64, 64),
    (1, 22, 56, 64),
    (1, 22, 64, 64),
)


def measure(
    model: H3VideoUpscalerTransformer,
    optimizer: torch.optim.Optimizer,
    shape: tuple[int, ...],
    upscale_mode: str = "spatiotemporal",
) -> dict:
    batch_size, frames, height, width = shape
    source_scale = 1 if upscale_mode == "temporal" else 2
    source_frames = frames if upscale_mode == "spatial" else source_latent_frames_for(frames)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        noisy = torch.randn(batch_size, LATENT_CHANNELS, frames, height, width, device="cuda")
        source = torch.randn(
            batch_size,
            LATENT_CHANNELS,
            source_frames,
            height // source_scale,
            width // source_scale,
            device="cuda",
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            velocity = model(
                noisy,
                torch.rand(batch_size, device="cuda"),
                source,
                torch.rand(batch_size, device="cuda"),
                torch.ones(batch_size, dtype=torch.bool, device="cuda"),
            )
        velocity.float().square().mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=False)  # DDP keeps gradient buckets allocated
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
    return {
        "peak_gb": torch.cuda.max_memory_reserved() / 2**30,
        "tokens_per_second": batch_size * frames * height * width / min(durations[1:]),
    }


def extrapolate_limit(measured: list[tuple[int, float]], budget_gb: float, failed_tokens: int) -> int:
    """
    Largest token count under the budget between the last fitting ladder step and the first failing one, from the
    peak-memory slope of the last two fitting steps (memory is close to linear in tokens at one setting).
    """
    if not measured:
        return 0
    if len(measured) < 2:
        return measured[-1][0]
    (tokens_a, peak_a), (tokens_b, peak_b) = measured[-2:]
    slope = (peak_b - peak_a) / max(1, tokens_b - tokens_a)  # GB per token
    if slope <= 0:
        return tokens_b
    return int(min(failed_tokens - 1, tokens_b + (budget_gb - peak_b) / slope))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", required=True, choices=sorted(MODEL_SIZES))
    parser.add_argument(
        "--settings",
        type=int,
        nargs="+",
        default=None,
        help="checkpointed blocks; default 0, d/2, d",
    )
    parser.add_argument("--margin-gb", type=float, default=3.0)
    parser.add_argument("--upscale-mode", default="spatiotemporal", choices=UPSCALE_MODES)
    arguments = parser.parse_args()
    torch._dynamo.config.cache_size_limit = DYNAMO_CACHE_SIZE_LIMIT
    torch.backends.cuda.matmul.allow_tf32 = True
    config = MODEL_SIZES[arguments.model_size]
    settings = arguments.settings or [0, config.depth // 2, config.depth]
    model = H3VideoUpscalerTransformer(config, RESIDUAL_MEAN, RESIDUAL_STD).cuda()
    model.compile_blocks(dynamic=True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, fused=True)
    ema = [
        parameter.detach().float().clone() for parameter in model.parameters()
    ]  # rank 0 EMA copy
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    budget_gb = total_gb - arguments.margin_gb
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"memory: {arguments.model_size} {arguments.upscale_mode} {parameters / 1e6:.1f}M parameters, EMA {sum(e.numel() for e in ema) * 4 / 2**30:.1f}"
        f" GB, GPU {total_gb:.1f} GB, budget {budget_gb:.1f} GB (margin {arguments.margin_gb} GB)",
        flush=True,
    )
    fits: dict[int, int] = {}
    for checkpointed in settings:
        model.checkpointed_blocks = checkpointed
        fits[checkpointed] = 0
        measured: list[tuple[int, float]] = []  # (tokens, peak GB) of the fitting ladder steps
        for shape in LADDER:
            tokens = shape[0] * shape[1] * shape[2] * shape[3]
            result = {"checkpointed": checkpointed, "shape": shape, "tokens": tokens}
            try:
                result.update(measure(model, optimizer, shape, arguments.upscale_mode))
            except torch.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=False)
                result["peak_gb"] = float("inf")
            print(
                json.dumps(
                    {
                        key: round(value, 2) if isinstance(value, float) else value
                        for key, value in result.items()
                    }
                ),
                flush=True,
            )
            if result["peak_gb"] > budget_gb:
                fits[checkpointed] = extrapolate_limit(measured, budget_gb, tokens)
                break
            measured.append((tokens, result["peak_gb"]))
            fits[checkpointed] = tokens
    bounds = []
    for checkpointed in settings:
        if fits[checkpointed] > (bounds[-1][0] if bounds else 0):
            bounds.append((fits[checkpointed], checkpointed))
    if bounds:
        bounds[-1] = (max(bounds[-1][0], 2 * MICRO_BATCH_TOKENS), bounds[-1][1])
    print(f"memory: largest fitting tokens per setting {fits}", flush=True)
    print(
        f'memory: proposed CHECKPOINTED_BLOCKS["{arguments.model_size}"] = {tuple(bounds)}',
        flush=True,
    )
    print(
        "memory: the last bound is raised to cover the largest micro-batch; check that the largest single window "
        "(1 x 22 x 64 x 64 = 90k tokens) fits at the last setting",
        flush=True,
    )


if __name__ == "__main__":
    main()
