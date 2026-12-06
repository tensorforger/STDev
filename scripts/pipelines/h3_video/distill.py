"""Launch the H3 video pair generator on GPU 1 and the student on GPU 0."""

import argparse
import fcntl
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import IO

from stdev.paths import TRAINING_RUNS_DIRECTORY

PREFIX = "stdev.pipelines.h3_video.distill."
DEFAULT_RUN = "h3_video_distill_1gpu_v1"


def start_worker(module: str, gpu: int, arguments: list[str], log: IO[str]) -> subprocess.Popen:
    environment = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "H3_VIDEO_LONG_WINDOW_SHARE": "0.10",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    }
    return subprocess.Popen(
        [sys.executable, "-I", "-u", "-m", PREFIX + module, *arguments],
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name")
    parser.add_argument("--multistep", action="store_true", help="Use timestep-conditioned 1–4 step reflow.")
    parser.add_argument("--prefill-minutes", type=float, default=10)
    parser.add_argument("--training-minutes", type=float, default=30)
    parser.add_argument(
        "--prefill-pid", type=int, help="Attach the already running generator for this run."
    )
    args = parser.parse_args()
    if args.run_name is None:
        args.run_name = "h3_video_multistep_distill_1gpu_v1" if args.multistep else DEFAULT_RUN
    root = TRAINING_RUNS_DIRECTORY / args.run_name
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if (root / "training_done").exists() or (root / "control/stop").exists():
        raise RuntimeError("Run is already complete or stopped")
    with (
        (logs / "launcher.lock").open("a") as lock,
        (logs / "generator.log").open("a") as gen_log,
        (logs / "trainer.log").open("a") as train_log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generator = None
        if args.prefill_pid is None:
            generator = start_worker("pairs", 1, ["--run-name", args.run_name], gen_log)
            pid = generator.pid
        else:
            pid = args.prefill_pid
            command = (
                (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().strip("\0").split("\0")
            )
            run = (
                command[command.index("--run-name") + 1] if "--run-name" in command else DEFAULT_RUN
            )
            if PREFIX + "pairs" not in command or run != args.run_name:
                raise ValueError("The supplied PID is not the pair generator for this run")
        descriptor = os.pidfd_open(pid)
        poller = select.poll()
        poller.register(descriptor, select.POLLIN)
        (logs / "generator.pid").write_text(str(pid))
        (logs / "launcher.pid").write_text(str(os.getpid()))
        try:
            trainer = start_worker(
                "trainer",
                0,
                [
                    "--run-name",
                    args.run_name,
                    "--prefill-seconds",
                    str(60 * args.prefill_minutes),
                    "--training-seconds",
                    str(60 * args.training_minutes),
                    *(["--multistep"] if args.multistep else []),
                ],
                train_log,
            )
            (logs / "trainer.pid").write_text(str(trainer.pid))
            while trainer.poll() is None:
                if (
                    poller.poll(0)
                    and not (root / "training_done").exists()
                    and not (root / "control/stop").exists()
                ):
                    (root / "control/stop").touch()
                    trainer.wait()
                    raise RuntimeError(
                        "Generator exited before training finished; student checkpoint requested"
                    )
                time.sleep(1)
            if trainer.returncode:
                raise RuntimeError(f"Trainer exited with code {trainer.returncode}")
            print("Trainer exited successfully", flush=True)
        finally:
            if not poller.poll(0):
                if (root / "training_done").exists() or (root / "control/stop").exists():
                    poller.poll(30000)
                if not poller.poll(0):
                    import signal

                    signal.pidfd_send_signal(descriptor, signal.SIGTERM)
            os.close(descriptor)
            if generator is not None:
                generator.wait()


if __name__ == "__main__":
    main()
