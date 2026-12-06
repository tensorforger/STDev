"""
Online data producer of the H3 video upscaler pretraining. CPU clip workers download vk-50k clips from R2 (training
clips only; the AR8 benchmark selection is held out), draw an upscale mode, a target shape (length mode, size,
aspect) and a crop, build the clean target frames (0..123 at the target size) and the input sequences of the mode
(clips.prepare_clip; clean or corrupted), and hand them to the encoders through /dev/shm. One encoder process per GPU
encodes the target once and the input sequences with the batched H3 encoder (bf16, compiled), applies the tiny VAE
variants (taeh3 pixel round trip, or taeh3 latents as input), cuts the chunk-aligned temporal windows (6 x 39 or
4 x 73 frames per clip, bit exact latent crops), computes the hff of every target window and writes shards of equally
shaped windows of one mode into the cache directory of their token class (latents_source [N, 24, T_s, h, w],
latents_target [N, 24, T_t, H, W], hff [N], variant_index [N]; the mode follows from the shapes).

Usage: python -m stdev.pipelines.h3_video.pretrain.producer --run-name NAME --encoder-gpus 5 6 7 [--max-seconds S]
"""

import argparse
import json
import multiprocessing
import queue
import random
import shutil
import signal
import threading
import time
import traceback
from multiprocessing.sharedctypes import SynchronizedArray
from multiprocessing.synchronize import Event
from pathlib import Path

import numpy as np
import torch

from stdev.data.shard_cache import (
    LATENT_CODEC,
    SCALAR_CODEC,
    evict_oldest_shards,
    list_shards,
    write_shard,
)
from stdev.hff.immerkaer import estimate_immerkaer
from stdev.paths import ENV_PATH
from stdev.pipelines.h3_video.pretrain.clips import (
    build_s3_client,
    download_clip,
    list_clip_keys,
    prepare_clip,
    window_layout,
)
from stdev.pipelines.h3_video.pretrain.config import (
    CACHE_SIZE_LIMIT_BYTES,
    CLIP_QUEUE_SIZE,
    CLIP_WORKERS,
    EVICTION_INTERVAL_SECONDS,
    H3_ENCODER_BFLOAT16,
    H3_VAE_DIRECTORY,
    LENGTH_MODES,
    PENDING_SHARD_MAX_SECONDS,
    SHARD_MICRO_BATCHES,
    SHARED_GPU_ENCODER_MEMORY_FRACTION,
    SHARED_GPU_ENCODER_PIECES_PER_CALL,
    SHARED_MEMORY_DIRECTORY,
    SOURCE_VARIANTS,
    TINY_VAE_PATH,
    TOKEN_CLASSES,
    UPSCALE_MODE_SHARES,
    ClipShape,
    token_class_of,
)
from stdev.storage.environment import load_env_file
from stdev.training.run_paths import RunPaths, data_run_paths

QUEUE_TIMEOUT_SECONDS = 1.0
STATE_SAVE_INTERVAL_SECONDS = 30.0
ENCODER_SHUTDOWN_TIMEOUT_SECONDS = 120.0
SHARD_CODECS = {
    "latents_source": LATENT_CODEC,
    "latents_target": LATENT_CODEC,
    "hff": SCALAR_CODEC,
    "variant_index": SCALAR_CODEC,
}


def counter_names() -> list[str]:
    return (
        [token_class.name for token_class in TOKEN_CLASSES]
        + [f"length_{mode}" for mode in LENGTH_MODES]
        + [f"mode_{mode}" for mode in UPSCALE_MODE_SHARES]
        + [f"variant_{name}" for name in SOURCE_VARIANTS]
        + ["clips", "clips_failed"]
    )


def put_until_stopped(target_queue: multiprocessing.Queue, item: object, stop_event: Event) -> bool:
    while not stop_event.is_set():
        try:
            target_queue.put(item, timeout=QUEUE_TIMEOUT_SECONDS)
            return True
        except queue.Full:
            continue
    return False


def run_clip_worker(
    key_queue: multiprocessing.Queue, clip_queue: multiprocessing.Queue, stop_event: Event, worker_index: int
) -> None:
    """
    Clip job: npy files in SHARED_MEMORY_DIRECTORY/<job>/ (target.npy, source_<i>.npy per input sequence) and a
    metadata dict on clip_queue.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import cv2

    cv2.setNumThreads(1)
    clip_queue.cancel_join_thread()
    client = build_s3_client()
    generator = random.Random(f"clip-{worker_index}-{time.time_ns()}")
    while not stop_event.is_set():
        try:
            key = key_queue.get(timeout=QUEUE_TIMEOUT_SECONDS)
        except queue.Empty:
            continue
        try:
            frames = download_clip(client, key)
            if frames is None:
                put_until_stopped(clip_queue, {"key": key, "failed": True}, stop_event)
                continue
            clip = prepare_clip(frames, generator)
        except Exception:
            print(f"producer: clip {key} failed\n{traceback.format_exc()}", flush=True)
            put_until_stopped(clip_queue, {"key": key, "failed": True}, stop_event)
            continue
        directory = Path(SHARED_MEMORY_DIRECTORY) / f"{worker_index}_{time.time_ns()}"
        directory.mkdir(parents=True)
        np.save(directory / "target.npy", clip["target"])
        for index, source in enumerate(clip["sources"]):
            np.save(directory / f"source_{index}.npy", source)
        shape: ClipShape = clip["shape"]
        job = {
            "key": key,
            "failed": False,
            "directory": str(directory),
            "shape": (shape.length_mode, shape.height, shape.width, shape.upscale_mode),
            "source_count": len(clip["sources"]),
            "variants": clip["variants"],
        }
        if not put_until_stopped(clip_queue, job, stop_event):
            shutil.rmtree(directory, ignore_errors=True)


def load_produced_counts(paths: RunPaths, names: list[str]) -> dict[str, int]:
    if not paths.producer_statistics.exists():
        return {name: 0 for name in names}
    produced = json.loads(paths.producer_statistics.read_text()).get("produced", {})
    return {name: int(produced.get(name, 0)) for name in names}


def run_encoder_worker(
    gpu_index: int,
    clip_queue: multiprocessing.Queue,
    run_root: str,
    stop_event: Event,
    produced_counts: SynchronizedArray,
    memory_fraction: float,
) -> None:
    """
    A loader thread reads clip jobs from /dev/shm into pinned tensors; the main thread encodes; a writer thread writes
    shards. Pending windows are grouped per shape and written as a shard of SHARD_MICRO_BATCHES micro-batches (or
    earlier, partially, after PENDING_SHARD_MAX_SECONDS). Waits while the encoder pause file exists.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from stdev.vaes.minimax_h3_vae import MiniMaxH3VAE
    from stdev.vaes.minimax_h3_video_fast_encoder import FastH3VideoEncoder
    from stdev.vaes.tiny_minimax_h3_vae import TinyMiniMaxH3VAE

    paths = RunPaths(Path(run_root))
    torch.cuda.set_device(gpu_index)
    device = torch.device("cuda", gpu_index)
    if memory_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(memory_fraction, device)
    torch._dynamo.config.cache_size_limit = 64
    names = counter_names()
    vae = MiniMaxH3VAE(str(H3_VAE_DIRECTORY), device=device, dtype=torch.bfloat16)
    del vae.model.decoder
    pieces_per_call = SHARED_GPU_ENCODER_PIECES_PER_CALL if memory_fraction < 1.0 else 8
    encoder = FastH3VideoEncoder(
        vae, use_bfloat16=H3_ENCODER_BFLOAT16, compile_encoder=True, pieces_per_call=pieces_per_call
    )
    tiny = TinyMiniMaxH3VAE(str(TINY_VAE_PATH), device=device)
    job_queue: queue.Queue = queue.Queue(maxsize=2)
    shard_queue: queue.Queue = queue.Queue(maxsize=8)
    loader_done = threading.Event()

    def count(name: str, amount: int = 1) -> None:
        with produced_counts.get_lock():
            produced_counts[names.index(name)] += amount

    def run_loader() -> None:
        while not stop_event.is_set():
            if paths.encoder_pause.exists():
                time.sleep(1.0)
                continue
            try:
                job = clip_queue.get(timeout=QUEUE_TIMEOUT_SECONDS)
            except queue.Empty:
                continue
            if job["failed"]:
                count("clips_failed")
                continue
            directory = Path(job["directory"])
            try:
                names = ["target.npy"] + [f"source_{index}.npy" for index in range(job["source_count"])]
                arrays = [np.load(directory / name) for name in names]
            finally:
                shutil.rmtree(directory, ignore_errors=True)
            job["tensors"] = [torch.from_numpy(array).pin_memory() for array in arrays]
            while not stop_event.is_set():
                try:
                    job_queue.put(job, timeout=QUEUE_TIMEOUT_SECONDS)
                    break
                except queue.Full:
                    continue
        loader_done.set()

    def run_writer() -> None:
        while True:
            item = shard_queue.get()
            if item is None:
                return
            token_class_name, windows = item
            tensors = {
                "latents_source": torch.stack([window["latents_source"] for window in windows]),
                "latents_target": torch.stack([window["latents_target"] for window in windows]),
                "hff": torch.stack([window["hff"] for window in windows]),
                "variant_index": torch.tensor([window["variant_index"] for window in windows], dtype=torch.float32),
            }
            write_shard(paths.cache / token_class_name, f"encoder{gpu_index}", tensors, SHARD_CODECS)
            count(token_class_name, len(windows))

    def to_video(frames: torch.Tensor) -> torch.Tensor:
        """
        args:
            frames: [T, H, W, 3], channel_order: RGB, dtype: uint8, pinned
        returns:
            video: [1, 3, T, H, W], pixel_values: [0...1], dtype: torch.float32
        """
        return frames.to(device, non_blocking=True).permute(3, 0, 1, 2)[None].float().div_(255.0)

    def encode_source(frames: torch.Tensor, variant: str) -> torch.Tensor:
        """
        returns:
            latents: [24, T_latent, h, w], normalized H3 latents of the input sequence (variant applied)
        """
        video = to_video(frames)
        if variant == "tiny_latents":
            return tiny.encode(video)[0].float()
        if variant == "tiny_roundtrip":
            video = tiny.decode(tiny.encode(video)).clamp(0.0, 1.0)[:, :, : video.shape[2]]
        return encoder.encode(video)[0]

    def encode_job(job: dict) -> list[tuple[ClipShape, dict]]:
        shape = ClipShape(*job["shape"])
        target_frames, source_frames = LENGTH_MODES[shape.length_mode]
        target_latent_frames, source_latent_frames = shape.target_latent_shape[0], shape.source_latent_shape[0]
        target_pixels = to_video(job["tensors"][0])  # [1, 3, 124, H, W]
        latents_target = encoder.encode(target_pixels)[0]  # [24, 37, H / 16, W / 16]
        latents_sources = [
            encode_source(job["tensors"][1 + index], job["variants"][index]) for index in range(job["source_count"])
        ]
        windows = []
        for target_start, phase, source_start in window_layout(shape.length_mode, shape.upscale_mode):
            pixel_start = 17 * target_start // 5
            window_pixels = target_pixels[:, :, pixel_start : pixel_start + target_frames]
            windows.append(
                (
                    shape,
                    {
                        "latents_target": latents_target[:, target_start : target_start + target_latent_frames].cpu(),
                        "latents_source": latents_sources[phase][
                            :, source_start : source_start + source_latent_frames
                        ].cpu(),
                        "hff": estimate_immerkaer(window_pixels).float()[0].cpu(),
                        "variant_index": SOURCE_VARIANTS.index(job["variants"][phase]),
                    },
                )
            )
            count(f"length_{shape.length_mode}")
            count(f"mode_{shape.upscale_mode}")
            count(f"variant_{job['variants'][phase]}")
        count("clips")
        return windows

    loader = threading.Thread(target=run_loader, daemon=True)
    writer = threading.Thread(target=run_writer, daemon=True)
    loader.start()
    writer.start()
    pending: dict[str, list[dict]] = {}
    pending_since: dict[str, float] = {}

    def flush(shape_name: str, token_class_name: str) -> None:
        shard_queue.put((token_class_name, pending.pop(shape_name)))
        pending_since.pop(shape_name, None)

    shape_classes: dict[str, str] = {}
    with torch.no_grad():
        while not (loader_done.is_set() and job_queue.empty()):
            try:
                job = job_queue.get(timeout=QUEUE_TIMEOUT_SECONDS)
            except queue.Empty:
                job = None
            if job is not None:
                for shape, window in encode_job(job):
                    shape_classes[shape.name] = token_class_of(shape).name
                    pending.setdefault(shape.name, []).append(window)
                    pending_since.setdefault(shape.name, time.monotonic())
                    if len(pending[shape.name]) >= shape.micro_batch_size * SHARD_MICRO_BATCHES:
                        flush(shape.name, shape_classes[shape.name])
            now = time.monotonic()
            for shape_name in [name for name, since in pending_since.items() if now - since > PENDING_SHARD_MAX_SECONDS]:
                flush(shape_name, shape_classes[shape_name])
    for shape_name in list(pending):
        flush(shape_name, shape_classes[shape_name])
    shard_queue.put(None)
    writer.join()


def main() -> None:
    load_env_file(ENV_PATH)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--encoder-gpus", type=int, nargs="+", required=True)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--clip-workers", type=int, default=CLIP_WORKERS)
    parser.add_argument("--shared-gpu", type=int, default=-1, help="encoder GPU shared with the benchmark watcher")
    arguments = parser.parse_args()
    names = counter_names()
    class_names = [token_class.name for token_class in TOKEN_CLASSES]

    paths = data_run_paths(arguments.run_name)
    paths.create()
    shutil.rmtree(SHARED_MEMORY_DIRECTORY, ignore_errors=True)
    Path(SHARED_MEMORY_DIRECTORY).mkdir(parents=True)
    training_keys, held_out_keys = list_clip_keys()
    state = json.loads(paths.producer_state.read_text()) if paths.producer_state.exists() else {"position": 0}
    position = int(state["position"])
    print(
        f"producer: {len(training_keys)} training clips ({len(held_out_keys)} held out), starting at {position}",
        flush=True,
    )

    context = multiprocessing.get_context("spawn")
    stop_event = context.Event()
    key_queue = context.Queue(maxsize=2 * arguments.clip_workers)
    clip_queue = context.Queue(maxsize=CLIP_QUEUE_SIZE)
    base_counts = load_produced_counts(paths, names)
    produced_counts = context.Array("q", [base_counts[name] for name in names])
    worker_processes = [
        context.Process(target=run_clip_worker, args=(key_queue, clip_queue, stop_event, index), daemon=True)
        for index in range(arguments.clip_workers)
    ]
    encoder_processes = [
        context.Process(
            target=run_encoder_worker,
            args=(
                gpu_index,
                clip_queue,
                str(paths.root),
                stop_event,
                produced_counts,
                SHARED_GPU_ENCODER_MEMORY_FRACTION if gpu_index == arguments.shared_gpu else 1.0,
            ),
        )
        for gpu_index in arguments.encoder_gpus
    ]
    for process in worker_processes + encoder_processes:
        process.start()

    def request_stop(signal_number: int, frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    start_time = time.monotonic()
    last_state_time = start_time
    last_eviction_time = start_time
    session_start_total = sum(produced_counts[names.index(name)] for name in class_names)

    def counts() -> dict[str, int]:
        return dict(zip(names, list(produced_counts)))

    def save_state() -> None:
        paths.producer_state.write_text(json.dumps({"position": position}))
        elapsed = time.monotonic() - start_time
        current_counts = counts()
        total = sum(current_counts[name] for name in class_names)
        statistics = {
            "produced": current_counts,
            "produced_samples_total": total,
            "produced_samples_this_session": total - session_start_total,
            "session_seconds": elapsed,
            "samples_per_second": (total - session_start_total) / max(elapsed, 1e-6),
            "clip_queue": clip_queue.qsize(),
            "key_position": position,
            "training_clips": len(training_keys),
            "encoder_gpus": arguments.encoder_gpus,
            "updated_at": time.time(),
        }
        temporary_path = paths.producer_statistics.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(statistics, indent=1))
        temporary_path.replace(paths.producer_statistics)

    def should_stop() -> bool:
        if stop_event.is_set() or paths.stop_request.exists():
            return True
        if arguments.max_seconds > 0 and time.monotonic() - start_time >= arguments.max_seconds:
            return True
        return not all(process.is_alive() for process in encoder_processes)

    def periodic() -> None:
        nonlocal last_state_time, last_eviction_time
        now = time.monotonic()
        if now - last_state_time >= STATE_SAVE_INTERVAL_SECONDS:
            save_state()
            current_counts = counts()
            total = sum(current_counts[name] for name in class_names)
            rate = (total - session_start_total) / max(now - start_time, 1e-6)
            print(
                f"producer: {total - session_start_total} windows this session ({rate:.2f}/s), "
                f"clips {current_counts['clips']} (failed {current_counts['clips_failed']}), "
                f"clip queue {clip_queue.qsize()}, key position {position}",
                flush=True,
            )
            last_state_time = now
        if now - last_eviction_time >= EVICTION_INTERVAL_SECONDS:
            deleted = evict_oldest_shards(paths.cache, CACHE_SIZE_LIMIT_BYTES)
            if deleted:
                print(f"producer: evicted {deleted} shards", flush=True)
            last_eviction_time = now

    while not should_stop():
        key = training_keys[position % len(training_keys)]
        try:
            key_queue.put(key, timeout=QUEUE_TIMEOUT_SECONDS)
            position += 1
        except queue.Full:
            pass
        periodic()

    stop_event.set()
    for process_queue in (key_queue, clip_queue):
        process_queue.cancel_join_thread()
    for process in encoder_processes:
        process.join(timeout=ENCODER_SHUTDOWN_TIMEOUT_SECONDS)
    save_state()
    for process in worker_processes + encoder_processes:
        if process.is_alive():
            process.terminate()
    shutil.rmtree(SHARED_MEMORY_DIRECTORY, ignore_errors=True)
    failed = [process.exitcode for process in encoder_processes if process.exitcode not in (0, None)]
    print(f"producer: stopped, shards {sum(len(list_shards(paths.cache / name)) for name in class_names)}", flush=True)
    if failed:
        raise SystemExit(f"producer: encoder exited with {failed}")


if __name__ == "__main__":
    main()
