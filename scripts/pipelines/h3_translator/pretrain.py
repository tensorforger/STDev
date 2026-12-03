"""
Launches the H3 -> FLUX.2 latent translator pretraining on this machine:

1. visual benchmark set (30 Axis-V1 images) in the data run, built once
2. producer on ENCODER_GPUS writing the rolling latent cache of the data run; waits until every pair type has
   WARMUP_MIN_SHARDS_PER_TYPE shards and WARMUP_MIN_SAMPLES samples were produced
3. benchmark watcher on the first encoder GPU, DDP trainer on TRAINING_GPUS (open ended schedule: the LR decay starts
   when `outputs/training/RUN/control/decay` appears, its content = decay length in hours)

Crashed producer / benchmark processes are restarted; a crashed or hung trainer is restarted from its latest
checkpoint up to MAX_TRAINER_RESTARTS times. Exits 0 when training is done, 1 when the trainer keeps failing.
`touch outputs/training/RUN/control/stop` saves a checkpoint and stops; relaunching the same command resumes.

Usage: python scripts/pipelines/h3_translator/pretrain.py --run-name RUN --data-run-name DATA [--learning-rate LR]

Multi-resolution fine-tune (random aspect and resolution up to 4 MP, shape-agnostic compile, see the trainer):
    python scripts/pipelines/h3_translator/pretrain.py --run-name h3_translator_v1_multires --data-run-name h3_multires_data --multires
        --init-checkpoint outputs/training/base/checkpoint_000050590.pt --learning-rate 3e-4 --accumulation 3
        --decay-start-hours 1.2 --decay-hours 0.8
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from stdev.paths import ENV_PATH, REPOSITORY_ROOT
from stdev.pipelines.flux2.pretrain.cache import list_shards
from stdev.pipelines.h3_translator.pretrain.config import (
    AREA_CLASSES,
    BASE_LEARNING_RATE,
    ENCODER_GPUS,
    MULTIRES_WARMUP_MIN_SAMPLES,
    MULTIRES_WARMUP_MIN_SHARDS_PER_CLASS,
    PAIR_TYPES,
    TRAINING_GPUS,
    WARMUP_MIN_SAMPLES,
    WARMUP_MIN_SHARDS_PER_TYPE,
)
from stdev.storage.environment import load_env_file
from stdev.training.run_paths import RunPaths, data_run_paths, training_run_paths

POLL_INTERVAL_SECONDS = 10.0
MAX_SERVICE_RESTARTS = 50
MAX_TRAINER_RESTARTS = 5
TRAINER_RESTART_DELAY_SECONDS = 60.0
TRAINER_SILENCE_LIMIT_SECONDS = 20 * 60.0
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


def cache_is_warm(data_paths: RunPaths, multires: bool) -> bool:
    groups = AREA_CLASSES if multires else PAIR_TYPES
    min_shards = MULTIRES_WARMUP_MIN_SHARDS_PER_CLASS if multires else WARMUP_MIN_SHARDS_PER_TYPE
    if not all(len(list_shards(data_paths.cache / group.name)) >= min_shards for group in groups):
        return False
    try:
        produced = json.loads(data_paths.producer_statistics.read_text())["produced_samples_total"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return False
    return produced >= (MULTIRES_WARMUP_MIN_SAMPLES if multires else WARMUP_MIN_SAMPLES)


def main() -> None:
    load_env_file(ENV_PATH)
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data-run-name", required=True)
    parser.add_argument("--learning-rate", type=float, default=BASE_LEARNING_RATE)
    parser.add_argument("--multires", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--decay-start-hours", type=float, default=0.0)
    parser.add_argument("--decay-hours", type=float, default=0.0)
    parser.add_argument("--accumulation", type=int, default=0)
    arguments = parser.parse_args()
    multires_arguments = ["--multires"] if arguments.multires else []

    paths = training_run_paths(arguments.run_name)
    data_paths = data_run_paths(arguments.data_run_name)
    paths.create()
    data_paths.create()
    python = sys.executable
    if not (data_paths.benchmark_set / "manifest.json").exists():
        build = start_process(
            [
                python,
                "-m",
                "stdev.pipelines.h3_translator.pretrain.benchmark",
                "--run-name",
                arguments.run_name,
                "--data-run-name",
                arguments.data_run_name,
                "--build",
            ],
            paths.logs / "benchmark_build.log",
            ENCODER_GPUS[:1],
        )
        if build.wait() != 0:
            raise SystemExit("launcher: benchmark set build failed")

    services = {
        "producer": (
            [
                python,
                "-m",
                "stdev.pipelines.h3_translator.pretrain.producer",
                "--run-name",
                arguments.data_run_name,
                "--encoder-gpus",
                *(str(gpu) for gpu in ENCODER_GPUS),
                *multires_arguments,
            ],
            None,
        ),
        "benchmark": (
            [
                python,
                "-m",
                "stdev.pipelines.h3_translator.pretrain.benchmark",
                "--run-name",
                arguments.run_name,
                "--data-run-name",
                arguments.data_run_name,
            ],
            ENCODER_GPUS[:1],
        ),
    }
    trainer_arguments = [
        python,
        "-m",
        "torch.distributed.run",
        "--nproc-per-node",
        str(len(TRAINING_GPUS)),
        "--master-port",
        "29516",
        "-m",
        "stdev.pipelines.h3_translator.pretrain.trainer",
        "--run-name",
        arguments.run_name,
        "--data-run-name",
        arguments.data_run_name,
        "--learning-rate",
        str(arguments.learning_rate),
        "--decay-start-hours",
        str(arguments.decay_start_hours),
        "--decay-hours",
        str(arguments.decay_hours),
        "--accumulation",
        str(arguments.accumulation),
        *multires_arguments,
    ]
    if arguments.init_checkpoint is not None:
        trainer_arguments += ["--init-checkpoint", str(arguments.init_checkpoint.resolve())]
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

    while not cache_is_warm(data_paths, arguments.multires):
        check_services()
        time.sleep(POLL_INTERVAL_SECONDS)
    print("launcher: cache warm, starting trainer", flush=True)

    trainer = start_process(trainer_arguments, paths.logs / "trainer.log", TRAINING_GPUS)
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
            trainer_log = paths.logs / "trainer.log"
            silent_seconds = time.time() - trainer_log.stat().st_mtime
            if (
                silent_seconds > TRAINER_SILENCE_LIMIT_SECONDS
                and time.time() - trainer_start_time > TRAINER_SILENCE_LIMIT_SECONDS
            ):
                print(
                    f"launcher: TRAINER HUNG (log silent for {silent_seconds:.0f}s), dumping stacks and killing",
                    flush=True,
                )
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
        print(
            f"launcher: TRAINER CRASHED with {trainer.returncode}, restart {trainer_restarts} from the latest checkpoint",
            flush=True,
        )
        time.sleep(TRAINER_RESTART_DELAY_SECONDS)
        trainer = start_process(trainer_arguments, paths.logs / "trainer.log", TRAINING_GPUS)
        trainer_start_time = time.time()

    stop_process(processes["producer"])
    while (
        paths.training_done.exists()
        and any(paths.snapshots.glob("*.safetensors"))
        and processes["benchmark"].poll() is None
    ):
        time.sleep(POLL_INTERVAL_SECONDS)
    stop_process(processes["benchmark"])
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
