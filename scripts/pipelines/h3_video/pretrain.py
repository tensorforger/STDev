"""
Launches the H3 video latent upscaler pretraining on this machine:

1. visual benchmark set (10 held-out clips, mixed shapes) in the data run, built once
2. producer on the encoder GPUs writing the rolling latent cache of the data run (skipped with --no-producer, e.g. for
   comparisons on a frozen cache); waits until every token class has WARMUP_MIN_SHARDS_PER_CLASS shards and
   WARMUP_MIN_SAMPLES windows were produced
3. visual benchmark watcher on the first encoder GPU (skipped with --no-watcher), DDP trainer on the training GPUs
   (fixed schedule of --training-hours with the LR decay over the last --decay-fraction)

Crashed producer / watcher processes are restarted; a crashed or hung trainer is restarted from its latest checkpoint
up to MAX_TRAINER_RESTARTS times. Exits 0 when training is done, 1 when the trainer keeps failing.
`touch outputs/training/RUN/control/stop` saves a checkpoint and stops; relaunching the same command resumes.

Usage:
    python scripts/pipelines/h3_video/pretrain.py --run-name h3_video_pretrain_v1 --data-run-name h3_video_data
        [--model-size s259m] [--training-gpus 0 1 2 3 4] [--encoder-gpus 5 6 7] [--training-hours 24]
Comparison on a frozen cache (no producer, no watcher; evaluate the snapshots afterwards):
    python scripts/pipelines/h3_video/pretrain.py --run-name h3_video_ab_s259m --data-run-name h3_video_data
        --model-size s259m --training-gpus 0 1 2 3 --no-producer --no-watcher --training-hours 1.5
        --snapshot-interval-seconds 1800 --cache-snapshot-before EPOCH --master-port 29531 --no-upload
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from stdev.data.shard_cache import list_shards
from stdev.paths import ENV_PATH, REPOSITORY_ROOT
from stdev.pipelines.h3_video.pretrain.config import (
    CLIP_WORKERS,
    DECAY_FRACTION,
    DEFAULT_MODEL_SIZE,
    ENCODER_GPUS,
    TOKEN_CLASSES,
    TRAINING_GPUS,
    TRAINING_HOURS,
    WARMUP_MIN_SAMPLES,
    WARMUP_MIN_SHARDS_PER_CLASS,
    WARMUP_TOKENS,
)
from stdev.storage.environment import load_env_file
from stdev.training.run_paths import RunPaths, data_run_paths, training_run_paths

POLL_INTERVAL_SECONDS = 10.0
MAX_SERVICE_RESTARTS = 50
MAX_TRAINER_RESTARTS = 5
TRAINER_RESTART_DELAY_SECONDS = 60.0
# The shape-agnostic compile of the blocks takes 10-20 min before the first log line of a fresh run.
TRAINER_SILENCE_LIMIT_SECONDS = 40 * 60.0
SHUTDOWN_TIMEOUT_SECONDS = 900.0


def start_process(
    arguments: list[str], log_path: Path, visible_gpus: tuple[int, ...] | None = None
) -> subprocess.Popen:
    environment = dict(os.environ)
    if visible_gpus is not None:
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in visible_gpus)
    log_file = log_path.open("a")
    print(f"launcher: {' '.join(arguments)} > {log_path}", flush=True)
    return subprocess.Popen(
        arguments,
        cwd=REPOSITORY_ROOT,
        env=environment,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def stop_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=SHUTDOWN_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def kill_hung_trainer(trainer: subprocess.Popen) -> None:
    """
    Dumps the Python stacks of all trainer ranks (faulthandler on SIGUSR1) into the log, then kills the whole
    torchrun process group.
    """
    for child in subprocess.run(["pgrep", "-P", str(trainer.pid)], capture_output=True, text=True).stdout.split():
        try:
            os.kill(int(child), signal.SIGUSR1)
        except ProcessLookupError:
            continue
    time.sleep(15.0)
    os.killpg(trainer.pid, signal.SIGKILL)
    trainer.wait()


def cache_is_warm(data_paths: RunPaths, minimum_samples: int = WARMUP_MIN_SAMPLES) -> bool:
    if not all(len(list_shards(data_paths.cache / group.name)) >= WARMUP_MIN_SHARDS_PER_CLASS for group in TOKEN_CLASSES):
        return False
    try:
        produced = json.loads(data_paths.producer_statistics.read_text())["produced_samples_total"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return False
    return produced >= minimum_samples


def main() -> None:
    load_env_file(ENV_PATH)
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data-run-name", required=True)
    parser.add_argument("--model-size", default=DEFAULT_MODEL_SIZE)
    parser.add_argument("--learning-rate", type=float, default=0.0)
    parser.add_argument("--warmup-tokens", type=int, default=WARMUP_TOKENS)
    parser.add_argument("--training-gpus", type=int, nargs="+", default=list(TRAINING_GPUS))
    parser.add_argument("--encoder-gpus", type=int, nargs="+", default=list(ENCODER_GPUS))
    parser.add_argument("--clip-workers", type=int, default=CLIP_WORKERS, help="CPU workers preparing vk-50k clips")
    parser.add_argument("--warmup-samples", type=int, default=WARMUP_MIN_SAMPLES, help="produced windows before training")
    parser.add_argument("--training-hours", type=float, default=TRAINING_HOURS)
    parser.add_argument("--decay-fraction", type=float, default=DECAY_FRACTION)
    parser.add_argument("--snapshot-interval-seconds", type=float, default=0.0)
    parser.add_argument("--cache-snapshot-before", type=float, default=0.0)
    parser.add_argument("--no-producer", action="store_true")
    parser.add_argument("--no-watcher", action="store_true")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--master-port", type=int, default=29530)
    arguments = parser.parse_args()
    if arguments.clip_workers < 1 or arguments.warmup_samples < 1 or arguments.warmup_tokens < 1:
        parser.error("--clip-workers, --warmup-samples and --warmup-tokens must be positive")

    paths = training_run_paths(arguments.run_name)
    data_paths = data_run_paths(arguments.data_run_name)
    paths.create()
    data_paths.create()
    python = sys.executable
    benchmark_module = "stdev.pipelines.h3_video.pretrain.benchmark"
    if not arguments.no_watcher and not (data_paths.benchmark_set / "manifest.json").exists():
        build_command = [python, "-I", "-m", benchmark_module, "--build", "--data-run-name", arguments.data_run_name]
        build = start_process(build_command, paths.logs / "benchmark_build.log", tuple(arguments.encoder_gpus[:1]))
        if build.wait() != 0:
            raise SystemExit("launcher: benchmark set build failed")

    services: dict[str, tuple[list[str], tuple[int, ...]]] = {}
    if not arguments.no_producer:
        producer_command = [python, "-I", "-m", "stdev.pipelines.h3_video.pretrain.producer", "--run-name"]
        producer_command += [arguments.data_run_name, "--encoder-gpus", *(str(gpu) for gpu in arguments.encoder_gpus)]
        producer_command += ["--clip-workers", str(arguments.clip_workers)]
        if not arguments.no_watcher:
            producer_command += ["--shared-gpu", str(arguments.encoder_gpus[0])]
        services["producer"] = (producer_command, None)
    if not arguments.no_watcher:
        watcher_command = [python, "-I", "-m", benchmark_module, "--watch", "--run-name", arguments.run_name]
        watcher_command += ["--data-run-name", arguments.data_run_name]
        services["benchmark"] = (watcher_command, tuple(arguments.encoder_gpus[:1]))
    trainer_arguments = [
        python, "-I", "-m", "torch.distributed.run", "--nproc-per-node", str(len(arguments.training_gpus)),
        "--master-port", str(arguments.master_port), "--no-python", python, "-I", "-u", "-m",
        "stdev.pipelines.h3_video.pretrain.trainer",
        "--run-name", arguments.run_name, "--data-run-name", arguments.data_run_name,
        "--model-size", arguments.model_size, "--learning-rate", str(arguments.learning_rate),
        "--warmup-tokens", str(arguments.warmup_tokens),
        "--training-hours", str(arguments.training_hours), "--decay-fraction", str(arguments.decay_fraction),
        "--cache-snapshot-before", str(arguments.cache_snapshot_before),
    ]  # fmt: skip
    if arguments.snapshot_interval_seconds > 0:
        trainer_arguments += ["--snapshot-interval-seconds", str(arguments.snapshot_interval_seconds)]
    if arguments.no_upload:
        trainer_arguments.append("--no-upload")
    training_gpus = tuple(arguments.training_gpus)
    processes = {
        name: start_process(command, paths.logs / f"{name}.log", gpus) for name, (command, gpus) in services.items()
    }
    restarts = {name: 0 for name in services}

    def check_services() -> None:
        for name, (command, gpus) in services.items():
            if processes[name].poll() is None or restarts[name] >= MAX_SERVICE_RESTARTS:
                continue
            if name == "benchmark" and paths.training_done.exists():
                continue
            restarts[name] += 1
            print(f"launcher: {name} exited with {processes[name].returncode}, restart {restarts[name]}", flush=True)
            processes[name] = start_process(command, paths.logs / f"{name}.log", gpus)

    while not cache_is_warm(data_paths, arguments.warmup_samples):
        check_services()
        time.sleep(POLL_INTERVAL_SECONDS)
    print("launcher: cache warm, starting trainer", flush=True)

    trainer = start_process(trainer_arguments, paths.logs / "trainer.log", training_gpus)
    stopping = False
    trainer_start_time = time.time()

    def handle_signal(signal_number: int, frame: object) -> None:
        nonlocal stopping
        stopping = True
        trainer.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    trainer_restarts = 0
    exit_code = 0
    while True:
        time.sleep(POLL_INTERVAL_SECONDS)
        check_services()
        if trainer.poll() is None:
            silent_seconds = time.time() - (paths.logs / "trainer.log").stat().st_mtime
            if (
                silent_seconds > TRAINER_SILENCE_LIMIT_SECONDS
                and time.time() - trainer_start_time > TRAINER_SILENCE_LIMIT_SECONDS
            ):
                print(f"launcher: TRAINER HUNG (log silent for {silent_seconds:.0f}s), dumping stacks", flush=True)
                kill_hung_trainer(trainer)
            else:
                continue
        if trainer.returncode == 0 or stopping or paths.training_done.exists():
            print(f"launcher: trainer exited with {trainer.returncode}", flush=True)
            break
        if trainer_restarts >= MAX_TRAINER_RESTARTS:
            print(f"launcher: TRAINER FAILED with {trainer.returncode} after {trainer_restarts} restarts", flush=True)
            exit_code = 1
            break
        trainer_restarts += 1
        print(f"launcher: TRAINER CRASHED with {trainer.returncode}, restart {trainer_restarts}", flush=True)
        time.sleep(TRAINER_RESTART_DELAY_SECONDS)
        trainer = start_process(trainer_arguments, paths.logs / "trainer.log", training_gpus)
        trainer_start_time = time.time()

    if "producer" in processes:
        stop_process(processes["producer"])
    if "benchmark" in processes:
        while paths.training_done.exists() and processes["benchmark"].poll() is None:
            time.sleep(POLL_INTERVAL_SECONDS)
        stop_process(processes["benchmark"])
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
