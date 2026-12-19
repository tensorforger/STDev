"""Coordinate independent workers and queued validation using child exits and filesystem events."""

import concurrent.futures as cf
import ctypes
import os
import subprocess
import sys

from stdev.pipelines.ayvae.compact import TAG, pool, run
from stdev.pipelines.ayvae.pretrain.config import read_json, write_json
from stdev.training.run_paths import training_run_paths

main = training_run_paths(TAG)
main.create()
root = pool(False)
root.mkdir(exist_ok=True, parents=True)
script = "scripts/pipelines/ayvae/compact.py"
sizes = (100, 20)


def execute(label: str, cmd: list[str], gpu: int | None = None) -> None:
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with (main.logs / f"{label}.log").open("a") as log:
        child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        print("started", label, child.pid, flush=True)
        result = child.wait()
        print("exit", label, result, flush=True)
        if result:
            write_json(main.logs / (label + ".error"), dict(code=result, command=cmd))
            raise RuntimeError(label)


def validate(size: int, gpu: int) -> None:
    paths = training_run_paths(run(size, False))
    jobs = paths.root / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    assert libc.inotify_add_watch(fd, os.fsencode(jobs), 128 | 256) >= 0
    while True:
        for path in sorted(jobs.glob("*.json"), key=lambda p: p.stat().st_mtime):
            info = read_json(path)
            label = info["label"]
            receipt = path.with_suffix(".ok")
            if not receipt.exists():
                execute(
                    f"eval_{size}_{label}",
                    [
                        "bash",
                        "scripts/pipelines/ayvae/compact_run/eval.sh",
                        str(size),
                        label,
                        "full" if info["axis"] else "visual",
                    ],
                    gpu,
                )
                receipt.touch()
            if label == "final":
                return
        os.read(fd, 65536)


def student(size: int) -> None:
    paths = training_run_paths(run(size, False))
    execute(f"train_{size}", ["bash", "scripts/pipelines/ayvae/compact_run/student.sh", str(size)])
    if not (paths.root / "finished.json").exists():
        raise RuntimeError(f"stopped {size}")
    if all((training_run_paths(run(s, False)).root / "finished.json").exists() for s in sizes):
        (root / "done").touch()
    execute(f"backup_{size}", ["bash", "scripts/pipelines/ayvae/compact_run/backup.sh", str(size)])


def supervise() -> None:
    with cf.ThreadPoolExecutor(8) as pool_threads:
        futures = [
            pool_threads.submit(
                execute,
                f"producer_{i}",
                [sys.executable, "-I", "-u", script, "--produce", str(i)],
                i,
            )
            for i in range(3)
        ]
        futures.extend(pool_threads.submit(student, s) for s in sizes)
        futures.extend(pool_threads.submit(validate, s, gpu) for gpu, s in enumerate(sizes))
        for f in cf.as_completed(futures):
            try:
                f.result()
            except Exception as e:
                print("error", e, flush=True)
                write_json(main.logs / "failure.error", dict(message=str(e)))
    execute("comparison", ["bash", "scripts/pipelines/ayvae/compact_run/compare.sh"])
    write_json(main.logs / "all.done", dict(success=True))


if __name__ == "__main__":
    supervise()
