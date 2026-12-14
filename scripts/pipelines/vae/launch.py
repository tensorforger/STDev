"""Run the VAE trainer and RGB producers with event-driven error and silence monitoring."""

import argparse
import asyncio
import os
import signal
import sys
import time
from pathlib import Path

from stdev.pipelines.vae.batches import RGB_SOURCES
from stdev.training.run_paths import data_run_paths, training_run_paths


async def supervise(
    command: list[str],
    log: Path,
    label: str,
    finished: asyncio.Event,
    ready: asyncio.Event | None = None,
) -> None:
    producer = ready is not None
    environment = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="3",
        MKL_NUM_THREADS="3",
        NCCL_CUMEM_HOST_ENABLE="0",
        PYTHONUNBUFFERED="1",
        OPENCV_IO_MAX_IMAGE_PIXELS="67108864",
    )
    if producer:
        environment["CUDA_VISIBLE_DEVICES"] = ""
    else:
        environment["TORCH_LOGS"] = "recompiles"
    log.parent.mkdir(exist_ok=True, parents=True)
    with log.open("ab", buffering=0) as stream:
        for attempt in range(1, 6 if producer else 4):
            if finished.is_set():
                return
            process = await asyncio.create_subprocess_exec(
                *command,
                env=environment,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
                limit=1024**2,
            )
            stream.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} UTC {label} attempt {attempt} pid {process.pid}\n".encode()
            )
            try:
                while True:
                    line = await asyncio.wait_for(
                        process.stdout.readline(), timeout=240 if producer else 180
                    )
                    if not line:
                        break
                    stream.write(line)
                    if producer and b"'rows':" in line and b"starting" not in line:
                        ready.set()
                    if any(
                        term in line
                        for term in (
                            b"Traceback",
                            b"OutOfMemory",
                            b"NCCL error",
                            b"failed:",
                            b"CRASHED",
                        )
                    ):
                        print(label, line.decode(errors="replace").strip(), flush=True)
                code = await process.wait()
                if not code and (not producer or finished.is_set()):
                    return
                print(label, "unexpected exit", code, log, flush=True)
            except TimeoutError:
                print(label, "HUNG, no log output", log, flush=True)
            finally:
                if process.returncode is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(process.wait(), timeout=35)
                    except TimeoutError:
                        os.killpg(process.pid, signal.SIGKILL)
                        await process.wait()
            if finished.is_set():
                return
            await asyncio.sleep(4)
    raise RuntimeError(f"{label} failed repeatedly, see {log}")


async def launch() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data-run", default="vae_data_v1")
    parser.add_argument(
        "--stage", default="rgb", choices=("rgb", "alpha", "joint", "rgb-dit", "alpha-dit", "pairs")
    )
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument(
        "--offline", action="store_true", help="Use prepared data without starting RGB producers"
    )
    args, extra = parser.parse_known_args()
    paths = training_run_paths(args.run_name)
    paths.create()
    if paths.training_done.exists():
        print("Already finished", args.run_name)
        return
    paths.stop_request.unlink(missing_ok=True)
    base = [sys.executable, "-I", "-u", "-m"]
    data = data_run_paths(args.data_run)
    finished = asyncio.Event()
    ready = []
    online = args.stage == "rgb" and not args.offline
    async with asyncio.TaskGroup() as group:
        if online:
            data.create()
            data.stop_request.unlink(missing_ok=True)
            for name in RGB_SOURCES:
                signal_ready = asyncio.Event()
                if any((data.cache / name).glob("*.npy")):
                    signal_ready.set()
                ready.append(signal_ready)
                command = [
                    *base,
                    "stdev.pipelines.vae.producer",
                    "--source",
                    name,
                    "--run-name",
                    args.data_run,
                ]
                log = training_run_paths(args.data_run).logs / f"{name}.log"
                group.create_task(supervise(command, log, name, finished, signal_ready))
        try:
            if ready:
                await asyncio.wait_for(asyncio.gather(*(event.wait() for event in ready)), 600)
            if args.stage in ("rgb-dit", "alpha-dit"):
                script = "learnability.py" if args.stage == "rgb-dit" else "layer_learnability.py"
                command = [
                    *base[:-1],
                    str(Path(__file__).with_name(script)),
                    "--run-name",
                    args.run_name,
                    *extra,
                ]
            elif args.stage == "pairs":
                command = [
                    *base[:-1],
                    str(Path(__file__).with_name("cache_pairs.py")),
                    "--pair-run",
                    args.run_name,
                    "--data-run",
                    args.data_run,
                    *extra,
                ]
            else:
                command = [
                    *base,
                    "stdev.pipelines.vae.train",
                    "--run-name",
                    args.run_name,
                    "--data-run",
                    args.data_run,
                    "--stage",
                    args.stage,
                    *extra,
                ]
            if args.gpus > 1:
                command = [
                    *base,
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc-per-node={args.gpus}",
                    "--no-python",
                    *command,
                ]
            await supervise(command, paths.logs / "train.log", args.run_name, finished)
            if args.stage == "pairs":
                paths.training_done.write_text(args.run_name + "\n")
        finally:
            finished.set()
            if online:
                data.stop_request.touch()
    print(
        "Exited",
        args.run_name,
        "finished" if paths.training_done.exists() else "stopped",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(launch())
