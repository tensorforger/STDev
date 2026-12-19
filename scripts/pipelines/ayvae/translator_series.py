"""Run the two-stage compact RGB translators in sequence with per-source evaluation and backup."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT, TRAINING_RUNS_DIRECTORY
from stdev.pipelines.ayvae.rgb_source import SHORT, SOURCES, pair_root

PIPELINE = Path(__file__).resolve().parent
PYTHON = [sys.executable, "-I", "-u"]
DISTRIBUTED = [*PYTHON, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8"]
EVALUATIONS = [
    "--native",
    "--calls 1",
    "--calls 2",
    "--calls 4",
    "--calls 2 --raw",
    "--calls 4 --raw",
    "--calls 4 --noise 0.5",
    "--calls 4 --noise 1",
]


def check_space(path: Path, minimum: float) -> None:
    free = shutil.disk_usage(path).free / 2**30
    print(time.ctime(), path, round(free, 2), "GiB available", flush=True)
    if free < minimum:
        raise RuntimeError(f"Need {minimum:.1f} GiB free at {path}")


def execute(logs: Path, name: str, cmd: list, gpu: int | None = None) -> None:
    receipt = logs / f"{name}.done"
    if receipt.exists():
        return
    environment = os.environ.copy()
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(time.ctime(), logs.parent.name, name, flush=True)
    path = logs / f"{name}.log"
    with path.open("a") as stream:
        result = subprocess.run(
            cmd, stdout=stream, stderr=subprocess.STDOUT, env=environment, cwd=REPOSITORY_ROOT
        )
    if result.returncode:
        raise RuntimeError(f"{path} exited {result.returncode}\n{path.read_text()[-1400:]}")
    receipt.touch()


def archive(folder: Path, file: str) -> None:
    key = f"{folder.name}/{file}"
    logs = folder / "logs"
    for attempt in range(3):
        try:
            execute(
                logs,
                "upload_" + Path(file).name,
                [
                    *PYTHON,
                    REPOSITORY_ROOT / "scripts/storage/upload_checkpoint.py",
                    folder / file,
                    "--bucket",
                    "checkpoints",
                    "--key",
                    key,
                ],
            )
            return
        except RuntimeError:
            if attempt == 2:
                raise
            time.sleep(15)


def reclaim(root: Path, keep_validation: bool = False) -> None:
    records = json.loads((root / "plan.json").read_text())["records"]
    for i in reversed(range(len(records))):
        for rank in range(8):
            pair = root / f"{i}_{rank}.npy"
            if keep_validation and i == len(records) - 1 and pair.exists():
                np.save(pair.with_suffix(".holdout.npy"), np.load(pair, mmap_mode="r")[:16])
            (root / f"{i}_{rank}_hff.npy").unlink(missing_ok=True)
            pair.unlink(missing_ok=True)


def run_one(name: str, ram: Path) -> None:
    root = pair_root(name)
    folder = TRAINING_RUNS_DIRECTORY / root.name
    logs = folder / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    if (logs / "complete").exists():
        return
    check_space(folder, 13)
    scratch = ram / root.name
    scratch.mkdir(parents=True, exist_ok=True)
    if not root.exists():
        root.symlink_to(scratch.resolve(), target_is_directory=True)
    assert root.resolve() == scratch.resolve()
    execute(logs, "plan", [*PYTHON, PIPELINE / "qwen_pairs.py", "--rgb", name, "--plan"])
    records = json.loads((root / "plan.json").read_text())["records"]
    width = SOURCES[name][-1]
    size = (
        sum(row["h"] * row["w"] * len(row["files"]) for row in records) * (32 + width // 4) / 32
        + 1000 * 8192 * width
    )
    existing = sum(p.stat().st_blocks * 512 for p in root.glob("*.npy"))
    check_space(root, 3 + max(0, size - existing) / 2**30)
    execute(logs, "encode", [*DISTRIBUTED, PIPELINE / "qwen_pairs.py", "--rgb", name])
    check_space(root, 2)
    execute(logs, "calibrate", [*PYTHON, PIPELINE / "qwen_calibrate.py", "--rgb", name])
    for stage, seconds in [("square", 2700), ("multi", 4500)]:
        current = folder.with_name(folder.name + "_square") if stage == "square" else folder
        current_logs = current / "logs"
        current_logs.mkdir(exist_ok=True, parents=True)
        check_space(current, 9)
        command = [*DISTRIBUTED, PIPELINE / "translator_production.py", "--rgb", name, stage]
        smoke = current.with_name(current.name + "_smoke") / "checkpoints"
        execute(current_logs, "smoke", command + ["--smoke"])
        execute(current_logs, "resume", command + ["--smoke", "--resume"])
        if (current / "checkpoints/latest.pt").exists():
            command.append("--resume")
        execute(current_logs, "train", command)
        event = json.loads((current / "curve.jsonl").read_text().splitlines()[-1])
        if event["seconds"] < seconds / (2 if name in SHORT else 1):
            (current_logs / "train.done").unlink(missing_ok=True)
            raise RuntimeError(f"{name} stopped at {event}")
        for path in [smoke / "latest.pt", *smoke.glob("[0-9]*_*.safetensors")]:
            path.unlink(missing_ok=True)
        with ThreadPoolExecutor(11) as pool:
            jobs = [
                pool.submit(archive, current, file)
                for file in ("final.safetensors", "raw.safetensors", "checkpoints/latest.pt")
            ]
            if stage == "multi":
                for gpu, options in enumerate(EVALUATIONS):
                    jobs.append(
                        pool.submit(
                            execute,
                            logs,
                            f"axis{gpu}",
                            [*PYTHON, PIPELINE / "qwen_axis.py", "--rgb", name, *options.split()],
                            gpu,
                        )
                    )
            for job in jobs:
                job.result()
        for path in [
            current / "checkpoints/latest.pt",
            *(current / "checkpoints").glob("[0-9]*_*.safetensors"),
        ]:
            path.unlink(missing_ok=True)
    output = ANALYSIS_OUTPUTS_DIRECTORY / root.name
    results = {p.parent.name: json.loads(p.read_text()) for p in output.glob("*/scores.json")}
    assert len(results) >= 8 and all(
        np.isfinite(row[field])
        for row in results.values()
        for field in ("patch_fid", "fid", "psnr")
    )
    (output / "summary.json").write_text(json.dumps(results, indent=2))
    reclaim(root)
    check_space(root, 2)
    retained = root.with_name(root.name + "_evaluation")
    retained.mkdir(exist_ok=True)
    for path in root.glob("axis[0-7].npy"):
        if not path.is_symlink():
            shutil.move(path, retained / path.name)
            path.symlink_to(retained / path.name)
    check_space(folder, 5)
    (logs / "complete").touch()
    print(time.ctime(), name, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", choices=SOURCES, nargs="+", default=list(SOURCES))
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    for source in args.sources:
        run_one(source, args.scratch)
