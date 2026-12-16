"""Launch and supervise the 48-hour Steppe-AyVAE run. Relaunch to resume a stopped run."""

import argparse
import fcntl
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

from stdev.paths import REPOSITORY_ROOT
from stdev.pipelines.ayvae.pretrain.config import (
    AXIS,
    ENCODER,
    RUN,
    STATISTICS,
    TEACHER,
    TEACHER_HASH,
    TRAINERS,
    TRAINING_DEVICES,
    read_json,
    window_directory,
    write_json,
    write_schedule,
)
from stdev.pipelines.ayvae.pretrain.seed import prepare
from stdev.pipelines.ayvae.pretrain.selection import selection
from stdev.pipelines.ayvae.pretrain.state import Clock, enqueue_upload, publish_cursor
from stdev.pipelines.ayvae.pretrain.upload import digest
from stdev.storage.checkpoints import (
    CHECKPOINT_BUCKET,
    download_checkpoint,
    latest_checkpoint,
    list_remote_checkpoints,
)
from stdev.storage.client import get_s3_client
from stdev.storage.environment import load_env_file
from stdev.training.run_paths import RunPaths, data_run_paths, training_run_paths

MODULE = "stdev.pipelines.ayvae.pretrain."
LIMITS = {"trainer": 4, "producer": 60, "benchmark": 12, "upload": 40}


def environment() -> None:
    load_env_file()
    os.environ.update(
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
        TORCHINDUCTOR_COMPILE_THREADS="8",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        HF_HUB_DISABLE_XET="1",
        TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT="50000",
        HF_HUB_DOWNLOAD_TIMEOUT="90",
        NCCL_CUMEM_HOST_ENABLE="0",
    )
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(hard, 65536)), hard))


def restore_remote(paths: RunPaths) -> None:
    """Fetch the latest verified checkpoint only into an empty run."""
    if latest_checkpoint(paths.checkpoints):
        raise ValueError("Local checkpoint exists, omit --restore-r2 to resume it")
    name = paths.root.name
    files = list_remote_checkpoints(name)
    if not files:
        raise FileNotFoundError(f"No remote checkpoint for {name}")
    key = f"{name}/{files[-1]}"
    info = get_s3_client().head_object(Bucket=CHECKPOINT_BUCKET, Key=key)
    temporary = paths.checkpoints / (files[-1] + ".download")
    download_checkpoint(name, files[-1], temporary)
    checksum = digest(temporary)
    if checksum != info["Metadata"]["sha256"]:
        temporary.unlink()
        raise ValueError(f"Checksum mismatch for {key}")
    temporary.replace(paths.checkpoints / files[-1])
    write_json(
        paths.root / "uploads" / Path(files[-1]).with_suffix(".json"),
        dict(
            key=key,
            sha256=checksum,
            size=info["ContentLength"],
            bucket=CHECKPOINT_BUCKET,
            time=time.time(),
        ),
    )
    print("Restored", key, checksum, flush=True)


def initialize(paths: RunPaths, data: RunPaths, remote: bool) -> None:
    """Set the producer cursor before it can evict any retained recovery data."""
    import torch

    if torch.cuda.device_count() != TRAINERS + 1:
        raise ValueError("Expected eight visible CUDA devices")
    if digest(TEACHER) != TEACHER_HASH:
        raise ValueError("AyVAE teacher hash mismatch")
    if not (AXIS / "low_rgb.npy").is_file():
        raise FileNotFoundError(AXIS)
    selection(paths)
    write_schedule(paths)
    if remote:
        restore_remote(paths)
    saved = latest_checkpoint(paths.checkpoints)
    if saved:
        payload = torch.load(saved, weights_only=True, mmap=True, map_location="cpu")
        if payload["data_run"] != data.root.name or payload["teacher_sha256"] != TEACHER_HASH:
            raise ValueError("Checkpoint data run or teacher mismatch")
        clock = Clock(**payload["state"])
        if not (data.root / "initialized.json").is_file():
            saved_producer = payload["producer"]
            write_json(data.producer_state, dict(saved_producer, next=clock.window))
            prepare(data.root.name, count=0)
        if not saved.with_suffix(".json").exists():
            write_json(
                saved.with_suffix(".json"),
                dict(**payload["state"], window=clock.window, upload=payload["upload"]),
            )
        if (
            read_json(saved.with_suffix(".json")).get("upload")
            and not (paths.root / "uploads" / (saved.stem + ".json")).exists()
        ):
            enqueue_upload(paths, saved)
        if not window_directory(data, clock.window).exists():
            state = read_json(data.producer_state)
            write_json(data.producer_state, dict(state, next=clock.window))
    else:
        if list_remote_checkpoints(paths.root.name):
            raise ValueError("Remote checkpoints exist. Use --restore-r2 to recover.")
        if not STATISTICS.is_file():
            raise FileNotFoundError(STATISTICS)
        clock = Clock()
        prepare(data.root.name)
    publish_cursor(data, paths, clock)
    if read_json(paths.root / "status.json").get("phase") == "stopped":
        (paths.control / "pause").unlink(missing_ok=True)
    for name in ("stop", "drain"):
        (paths.control / name).unlink(missing_ok=True)
    (paths.root / "exit.json").unlink(missing_ok=True)
    print("Ready", paths.root.name, "from", saved or "initialization", flush=True)


def start(paths: RunPaths, data: RunPaths, role: str) -> subprocess.Popen:
    python = [sys.executable, "-I", "-u", "-m"]
    command = [*python, MODULE + role]
    if role == "trainer":
        command = [
            *python,
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={TRAINERS}",
            "--no-python",
            *command,
        ]
        devices = ",".join(map(str, TRAINING_DEVICES))
    else:
        devices = "" if role == "upload" else str(ENCODER)
    if role != "producer":
        command.extend(["--run-name", paths.root.name])
    if role in {"producer", "trainer"}:
        command.extend(["--data-run-name", data.root.name])
    with (paths.logs / f"{role}.log").open("a") as log:
        print(
            time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "starting",
            role,
            file=log,
            flush=True,
        )
        process = subprocess.Popen(
            command,
            cwd=REPOSITORY_ROOT,
            start_new_session=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print("Started", role, process.pid, "devices", devices, flush=True)
    return process


def terminate(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def notify(paths: RunPaths, message: str) -> None:
    """Keep an errors-only log and notify attached terminal clients."""
    line = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()) + " " + message
    print(line, flush=True)
    with (paths.logs / "alerts.log").open("a") as log:
        print(line, file=log)
    if os.environ.get("TMUX"):
        subprocess.run(["tmux", "display-message", f"{paths.root.name} {message}"], check=False)


def supervise(paths: RunPaths, data: RunPaths) -> None:
    """Restart isolated services and restore the trainer from its latest committed step."""
    processes = {}
    started = {}
    offsets = {}
    attempts = dict.fromkeys(LIMITS, 0)
    retry = dict.fromkeys(LIMITS, 0.0)
    draining = False
    warned = False
    try:
        while True:
            now = time.time()
            for role, process in list(processes.items()):
                code = process.poll()
                log = paths.logs / f"{role}.log"
                if log.is_file() and offsets[role] < log.stat().st_size:
                    with log.open("rb") as stream:
                        stream.seek(offsets[role])
                        recent = stream.read()
                        offsets[role] = stream.tell()
                    if any(
                        marker in recent
                        for marker in (
                            b"Traceback (most recent call last)",
                            b"OutOfMemoryError",
                            b"NCCL error",
                        )
                    ):
                        notify(paths, f"Error in {log.name}, check {log}")
                if code is None and role == "trainer":
                    status = read_json(paths.root / "status.json")
                    silence = now - max(started[role], status.get("updated", 0))
                    warming = (
                        started[role] > status.get("updated", 0) or status.get("phase") == "warming"
                    )
                    if silence > (600 if warming else 110):
                        if not warned:
                            notify(paths, f"Trainer heartbeat missing for {silence:.0f}s")
                            warned = True
                        if silence > (1200 if warming else 420):
                            notify(paths, "HUNG trainer, restarting")
                            terminate(process)
                            code = process.returncode or 1
                    else:
                        warned = False
                if code is None:
                    continue
                del processes[role]
                if role == "trainer" and code == 0:
                    phase = read_json(paths.root / "status.json").get("phase")
                    if phase in {"completed", "stopped"}:
                        draining = True
                        (paths.control / "drain").touch()
                        print("Finishing pending evaluations and uploads", flush=True)
                        if "producer" in processes:
                            terminate(processes.pop("producer"))
                        break
                if draining and code == 0:
                    continue
                attempts[role] += 1
                notify(paths, f"CRASHED {role} exit {code}, restart {attempts[role]}")
                if attempts[role] > LIMITS[role]:
                    raise RuntimeError(f"{role} exceeded its restart limit")
                retry[role] = now + min(90, 10 * attempts[role])
            desired = {"upload", "benchmark"} if draining else set(LIMITS)
            for role in ("producer", "benchmark", "upload", "trainer"):
                if role not in desired or role in processes or now < retry[role]:
                    continue
                if draining:
                    pending = (
                        paths.root / "jobs" if role == "benchmark" else paths.checkpoints / "upload"
                    )
                    if not any(pending.glob("*.json" if role == "benchmark" else "*.pt")):
                        continue
                log = paths.logs / f"{role}.log"
                offsets[role] = log.stat().st_size if log.is_file() else 0
                processes[role] = start(paths, data, role)
                started[role] = time.time()
            if (
                draining
                and not processes
                and not any((paths.root / "jobs").glob("*.json"))
                and not any((paths.checkpoints / "upload").glob("*.pt"))
            ):
                return
            write_json(
                paths.root / "services.json",
                dict(
                    updated=now,
                    launcher=os.getpid(),
                    processes={k: v.pid for k, v in processes.items()},
                    restarts=attempts,
                    draining=draining,
                ),
            )
            time.sleep(3)
    finally:
        if "trainer" in processes and processes["trainer"].poll() is None:
            paths.stop_request.touch()
            try:
                processes["trainer"].wait(timeout=240)
            except subprocess.TimeoutExpired:
                terminate(processes["trainer"])
        for process in processes.values():
            terminate(process)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=RUN)
    parser.add_argument("--data-run-name")
    parser.add_argument("--restore-r2", action="store_true")
    args = parser.parse_args()
    environment()
    paths = training_run_paths(args.run_name)
    data = data_run_paths(args.data_run_name or args.run_name)
    paths.create()
    data.create()
    with (
        (paths.root / "launcher.lock").open("a") as lock,
        (data.root / "producer.lock").open("a") as data_lock,
    ):
        for handle in (lock, data_lock):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if paths.training_done.exists() and not (paths.root / "exit.json").exists():
            print("Resuming final checkpoint and draining any unfinished jobs", flush=True)
        elif paths.training_done.exists() and read_json(paths.root / "exit.json").get("success"):
            print("Training already completed", flush=True)
            return
        signal.signal(signal.SIGTERM, lambda *_: paths.stop_request.touch())
        signal.signal(signal.SIGINT, lambda *_: paths.stop_request.touch())
        success = False
        try:
            initialize(paths, data, args.restore_r2)
            supervise(paths, data)
            success = True
        finally:
            phase = read_json(paths.root / "status.json").get("phase")
            write_json(
                paths.root / "exit.json", dict(success=success, time=time.time(), phase=phase)
            )
            notify(paths, f"EXIT {phase} success={success}")


if __name__ == "__main__":
    main()
