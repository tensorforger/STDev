"""Synchronize eight independent hour clocks after warmup, reporting failures and exits."""

import argparse
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stdev.paths import DEV_DIRECTORY
from stdev.pipelines.ayvae.scaling import ROOT

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "smoke", "validate", "axis"])
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    smoke = options.stage == "smoke"
    base = DEV_DIRECTORY / "all_smoke" if smoke else ROOT
    directory = base / "logs"
    directory.mkdir(exist_ok=True, parents=True)
    if (
        options.stage == "train"
        and not options.resume
        and any((base / str(rank) / "curve.jsonl").exists() for rank in range(8))
    ):
        raise FileExistsError("Existing curves. Use a fresh run or --resume.")
    environment = dict(
        os.environ,
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
        TORCHINDUCTOR_COMPILE_THREADS="8",
        TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT="50000",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
    )

    def run(rank: int) -> None:
        script = "train" if smoke else options.stage
        arguments = [sys.executable, "-I", "-u", str(HERE / f"{script}.py"), str(rank)]
        if smoke:
            arguments.extend(["--smoke", "300", "--label", "all_smoke"])
        if options.resume and script == "train":
            arguments.append("--resume")
        settings = dict(environment, CUDA_VISIBLE_DEVICES=str(rank))
        if script == "train" and not smoke:
            settings.update(
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT="29625",
                WORLD_SIZE="8",
                RANK=str(rank),
                LOCAL_RANK="0",
            )
        with (directory / f"{options.stage}_{rank}.log").open(
            "a" if options.resume else "w"
        ) as log:
            process = subprocess.Popen(
                arguments, env=settings, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            started = False
            finished = threading.Event()
            last_output = time.monotonic()

            def watch_silence() -> None:
                while not finished.wait(60):
                    silent = time.monotonic() - last_output
                    if started and silent > 180:
                        print(
                            "HUNG", rank, round(silent), "seconds since trainer output", flush=True
                        )
                        return

            observer = threading.Thread(target=watch_silence, daemon=True)
            observer.start()
            for line in process.stdout:
                last_output = time.monotonic()
                log.write(line)
                log.flush()
                if "training start" in line:
                    started = True
                if any(
                    word in line
                    for word in (
                        "Traceback",
                        "OutOfMemory",
                        "FAILED",
                        "HUNG",
                        "RuntimeError",
                        "Killed",
                        "Error:",
                    )
                ) or (started and "Recompiling" in line):
                    print(rank, line.strip(), flush=True)
            finished.set()
            code = process.wait()
            print(options.stage, rank, "exit", code, flush=True)
            if code:
                raise subprocess.CalledProcessError(code, arguments)

    with ThreadPoolExecutor(8) as workers:
        list(workers.map(run, range(8)))
    if options.stage == "validate":
        sys.path.insert(0, str(HERE))
        from validate import combine

        combine()


if __name__ == "__main__":
    main()
