"""
Online rectified flow distillation pairs of the H3 -> FLUX.2 translator (the FLUX.2 pair generator with the
translator teacher). Generator processes (one per GPU) take H3 latents from the pretraining cache (pair types in the
pretraining count shares, inputs with their corruptions), draw a condition (hff: true / uniform random / null; CFG scale
for part of the non-null samples, negative = null hff) and a noise seed, sample the teacher and write safetensors
shards (latents_source: H3, latents_generated: FLUX.2 fp16) into the run's pair directory.

`--multires`: inputs of the multi-resolution fine-tune cache (one sample per shard, area classes in equal shares by
deficit), one pair per output shard in the class directory, shape-agnostic compiled teacher (MULTIRES_TEACHER_*).

Usage: CUDA_VISIBLE_DEVICES=0 python -m stdev.pipelines.h3_translator.distill.pairs --run-name RUN --generator-index 0 [--multires]
"""

import argparse
import json
import os
import queue
import random
import threading
import time
from collections import Counter
from pathlib import Path

import torch

from stdev.pipelines.flux2.distill.pairs import load_job, pairs_directory, write_pair_shard
from stdev.pipelines.flux2.distill.student import seeded_noise
from stdev.pipelines.flux2.model import LATENT_CHANNELS, shift_sigmas
from stdev.pipelines.flux2.pretrain.cache import list_shards
from stdev.pipelines.h3_translator.distill.config import (
    MULTIRES_INPUT_CACHE,
    MULTIRES_TEACHER_CHECKPOINT,
    MULTIRES_TEACHER_WEIGHTS,
    PRETRAIN_CACHE,
    SHARD_SAMPLES,
    TEACHER_BATCH_SIZE,
    TEACHER_CHECKPOINT,
    TEACHER_SHIFT,
    TEACHER_STEPS,
    TEACHER_WEIGHTS,
)
from stdev.pipelines.h3_translator.distill.student import build_teacher
from stdev.pipelines.h3_translator.model import H3TranslatorTransformer
from stdev.pipelines.h3_translator.pretrain.config import AREA_CLASSES, PAIR_TYPES

PREFETCHED_JOBS = 3
STATISTICS_INTERVAL_SECONDS = 30.0
INFERENCE_DTYPE = torch.bfloat16
DYNAMO_CACHE_SIZE_LIMIT = 64


def load_teacher(
    device: torch.device,
    checkpoint_path: Path = TEACHER_CHECKPOINT,
    weights: str = TEACHER_WEIGHTS,
    dynamic: bool = False,
) -> H3TranslatorTransformer:
    """
    Pretrained translator (weights of checkpoint_path), bf16 with float32 linear base and residual statistics,
    compiled blocks (shape-agnostic with dynamic).
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_teacher(checkpoint, weights)
    del checkpoint
    model = model.to(device, INFERENCE_DTYPE).eval().requires_grad_(False)
    model.linear_base.float()
    model.residual_mean = model.residual_mean.float()
    model.residual_std = model.residual_std.float()
    model.compile_blocks(dynamic=dynamic)
    return model


@torch.no_grad()
def sample_teacher(
    model: H3TranslatorTransformer,
    latents_source: torch.Tensor,
    noise: torch.Tensor,
    hff: torch.Tensor,
    guidance: torch.Tensor,
    steps: int = TEACHER_STEPS,
    shift: float = TEACHER_SHIFT,
) -> torch.Tensor:
    """
    Euler sampling of the residual flow from given noise; with any guidance != 1 every sample is evaluated with its hff
    and the null hff in one doubled batch: velocity = negative + guidance * (positive - negative).

    args:
        latents_source: [B, 24, h, w], normalized H3 latents
        noise: [B, 32, 2h, 2w], unit gaussian (residual space, sigma 1)
        hff: [B], values: [0...1], NaN = null embedding
        guidance: [B], >= 1
    returns:
        latents: [B, 32, 2h, 2w], normalized FLUX.2 latents, dtype: torch.float32
    """
    batch_size = latents_source.shape[0]
    latents_base = model.linear_base(latents_source)
    hff_mask = ~torch.isnan(hff)
    hff_values = torch.nan_to_num(hff, nan=0.0).float()
    guided = bool((guidance != 1.0).any())
    repeats = 2 if guided else 1
    if guided:
        assert bool(hff_mask.all()), "guided samples need a positive hff"
        model_hff = torch.cat([hff_values, torch.zeros_like(hff_values)])
        model_mask = torch.cat([hff_mask, torch.zeros_like(hff_mask)])
    else:
        model_hff = hff_values
        model_mask = hff_mask
    source = latents_source.repeat(repeats, 1, 1, 1).to(INFERENCE_DTYPE)
    base_input = latents_base.repeat(repeats, 1, 1, 1).to(INFERENCE_DTYPE)
    scale = guidance.float().view(batch_size, 1, 1, 1)
    samples = noise.float()
    sigmas = shift_sigmas(torch.linspace(1.0, 0.0, steps + 1, device=noise.device), shift)
    for current_sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        model_input = samples.repeat(repeats, 1, 1, 1)
        velocity = model(
            model_input.to(INFERENCE_DTYPE),
            current_sigma.expand(model_input.shape[0]),
            source,
            base_input,
            model_hff,
            model_mask,
        ).float()
        if guided:
            positive, negative = velocity.chunk(2)
            velocity = negative + scale * (positive - negative)
        samples = samples + (next_sigma - current_sigma) * velocity
    return model.from_residual(samples, latents_base)


def run_multires_generator(run_name: str, generator_index: int) -> None:
    """
    One pair per input sample of its own shape: the area class with the largest deficit against its count share, a
    random input of that class, teacher sampling with batch 1 (doubled for guided samples), one output shard.
    """
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch._dynamo.config.cache_size_limit = DYNAMO_CACHE_SIZE_LIMIT
    output_directory = pairs_directory(run_name)
    output_directory.mkdir(parents=True, exist_ok=True)
    writer_name = f"generator{generator_index}"
    statistics_path = output_directory / f"statistics_{writer_name}.json"
    model = load_teacher(device, MULTIRES_TEACHER_CHECKPOINT, MULTIRES_TEACHER_WEIGHTS, dynamic=True)
    shard_paths = {area_class.name: list_shards(MULTIRES_INPUT_CACHE / area_class.name) for area_class in AREA_CLASSES}
    generator = random.Random(int.from_bytes(os.urandom(8), "little"))
    produced: Counter = Counter()
    if statistics_path.exists():
        produced.update(json.loads(statistics_path.read_text()).get("produced", {}))
    jobs: queue.Queue = queue.Queue(maxsize=4 * PREFETCHED_JOBS)

    def prefetch() -> None:
        planned: Counter = Counter(produced)
        while True:
            total = sum(planned.values()) + 1
            area_class = max(
                AREA_CLASSES, key=lambda candidate: candidate.count_share - planned[candidate.name] / total
            )
            planned[area_class.name] += 1
            try:
                jobs.put(
                    (area_class, load_job(area_class, shard_paths[area_class.name], generator, count=1, input_shards=1))
                )
            except Exception as error:
                jobs.put(error)
                return

    threading.Thread(target=prefetch, daemon=True).start()
    start_time = time.perf_counter()
    last_statistics = 0.0
    session_samples = 0
    session_megapixels = 0.0
    print(f"{writer_name}: started (multires)", flush=True)
    while True:
        item = jobs.get()
        if isinstance(item, Exception):
            raise item
        area_class, job = item
        latents_source = job["latents_source"].to(device)  # [1, 24, h, w]
        noise = seeded_noise(
            job["noise_seed"], (LATENT_CHANNELS, 2 * latents_source.shape[2], 2 * latents_source.shape[3]), device
        )
        latents = sample_teacher(model, latents_source, noise, job["hff"].to(device), job["guidance"].to(device))
        write_pair_shard(
            output_directory / area_class.name,
            writer_name,
            {**job, "latents_source": job["latents_source"].half(), "latents_generated": latents.half().cpu()},
        )
        produced[area_class.name] += 1
        session_samples += 1
        session_megapixels += latents.shape[2] * latents.shape[3] * 64 / 1e6
        now = time.perf_counter()
        if now - last_statistics > STATISTICS_INTERVAL_SECONDS:
            elapsed = now - start_time
            statistics_path.write_text(
                json.dumps({"produced": dict(produced), "samples_per_second": session_samples / elapsed})
            )
            print(
                f"{writer_name}: {sum(produced.values())} samples, {session_samples / elapsed:.2f} samples/s, "
                f"{session_megapixels / elapsed:.2f} MP/s, {json.dumps(dict(produced))}",
                flush=True,
            )
            last_statistics = now


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--generator-index", type=int, required=True)
    parser.add_argument("--multires", action="store_true")
    arguments = parser.parse_args()
    if arguments.multires:
        run_multires_generator(arguments.run_name, arguments.generator_index)
        return
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch._dynamo.config.cache_size_limit = DYNAMO_CACHE_SIZE_LIMIT
    output_directory = pairs_directory(arguments.run_name)
    output_directory.mkdir(parents=True, exist_ok=True)
    writer_name = f"generator{arguments.generator_index}"
    statistics_path = output_directory / f"statistics_{writer_name}.json"
    model = load_teacher(device)
    shard_paths = {pair_type.name: list_shards(PRETRAIN_CACHE / pair_type.name) for pair_type in PAIR_TYPES}
    generator = random.Random(int.from_bytes(os.urandom(8), "little"))
    produced: Counter = Counter()
    if statistics_path.exists():
        produced.update(json.loads(statistics_path.read_text()).get("produced", {}))
    jobs: queue.Queue = queue.Queue(maxsize=PREFETCHED_JOBS)

    def prefetch() -> None:
        planned: Counter = Counter(produced)
        while True:
            total = sum(planned.values()) + 1
            pair_type = max(PAIR_TYPES, key=lambda candidate: candidate.count_share - planned[candidate.name] / total)
            planned[pair_type.name] += SHARD_SAMPLES[pair_type.name]
            try:
                jobs.put(
                    (
                        pair_type,
                        load_job(
                            pair_type, shard_paths[pair_type.name], generator, count=SHARD_SAMPLES[pair_type.name]
                        ),
                    )
                )
            except Exception as error:
                jobs.put(error)
                return

    threading.Thread(target=prefetch, daemon=True).start()
    start_time = time.perf_counter()
    last_statistics = 0.0
    session_samples = 0
    print(f"{writer_name}: started", flush=True)
    while True:
        item = jobs.get()
        if isinstance(item, Exception):
            raise item
        pair_type, job = item
        batch_size = TEACHER_BATCH_SIZE[pair_type.name]
        is_guided = job["guidance"] != 1.0
        generated: list[torch.Tensor] = []
        for group in (~is_guided, is_guided):
            indices = torch.nonzero(group).flatten()
            group_batch = batch_size if group is not is_guided else max(1, batch_size // 2)
            for start in range(0, len(indices), group_batch):
                part = indices[start : start + group_batch]
                noise = seeded_noise(job["noise_seed"][part], (LATENT_CHANNELS, *pair_type.target_latent_size), device)
                latents = sample_teacher(
                    model,
                    job["latents_source"][part].to(device),
                    noise,
                    job["hff"][part].to(device),
                    job["guidance"][part].to(device),
                )
                generated.append(latents.half().cpu())
        write_pair_shard(
            output_directory / pair_type.name,
            writer_name,
            {**job, "latents_source": job["latents_source"].half(), "latents_generated": torch.cat(generated)},
        )
        produced[pair_type.name] += len(job["hff"])
        session_samples += len(job["hff"])
        now = time.perf_counter()
        if now - last_statistics > STATISTICS_INTERVAL_SECONDS:
            rate = session_samples / (now - start_time)
            statistics_path.write_text(json.dumps({"produced": dict(produced), "samples_per_second": rate}))
            print(
                f"{writer_name}: {sum(produced.values())} samples, {rate:.2f} samples/s, {json.dumps(dict(produced))}",
                flush=True,
            )
            last_statistics = now


if __name__ == "__main__":
    main()
