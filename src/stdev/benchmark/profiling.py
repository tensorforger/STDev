"""
Speed and memory measurement of CUDA callables (batch 1 latency, peak VRAM).
"""

import time
from typing import Callable

import numpy as np
import torch

BYTES_PER_MEGABYTE = 2**20


@torch.no_grad()
def measure_latency(function: Callable[[], object], warmup_iterations: int, iterations: int) -> dict[str, float]:
    """
    returns:
        mean and p95 synchronized wall time per call in ms
    """
    for _ in range(warmup_iterations):
        function()
    torch.cuda.synchronize()
    latencies_ms = []
    for _ in range(iterations):
        start_time = time.perf_counter()
        function()
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - start_time) * 1000)
    return {"mean": float(np.mean(latencies_ms)), "p95": float(np.percentile(latencies_ms, 95))}


@torch.no_grad()
def measure_peak_memory(function: Callable[[], object]) -> float:
    """
    returns:
        peak allocated CUDA memory during one call above the level before it (weights excluded), MB
    """
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    function()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline_bytes) / BYTES_PER_MEGABYTE


@torch.no_grad()
def measure_model_memory(
    load_weights: Callable[[], object], forward: Callable[[], object], iterations: int
) -> dict[str, float]:
    """
    Peak allocated CUDA memory of `forward` with the weights included: counted from the level before `load_weights`.

    returns:
        peak_vram_mb, weights_vram_mb
    """
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline_bytes = torch.cuda.memory_allocated()
    load_weights()
    torch.cuda.synchronize()
    weights_bytes = torch.cuda.memory_allocated() - baseline_bytes
    torch.cuda.reset_peak_memory_stats()
    for _ in range(iterations):
        output = forward()
        del output
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated() - baseline_bytes
    return {"peak_vram_mb": peak_bytes / BYTES_PER_MEGABYTE, "weights_vram_mb": weights_bytes / BYTES_PER_MEGABYTE}
