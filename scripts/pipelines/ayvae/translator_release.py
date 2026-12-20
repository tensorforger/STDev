"""Check compact base and student exports and queue the common unit-noise evaluation."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

from safetensors import safe_open

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.ayvae.rgb_source import SOURCES
from stdev.pipelines.ayvae.translator import run

VAES = ("qwen", "ming", *SOURCES, "production")
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_release"
PYTHON = [sys.executable, "-I", "-u"]


def verify(name: str, calls: int, variant: str) -> dict:
    folder = run(name + ("_rf4" if calls == 1 else ""))
    path = folder / f"{variant}.safetensors"
    with safe_open(path, framework="pt") as source:
        info = json.loads(source.metadata()["translator"])
        assert info["weights"] == ("ema" if variant == "final" else "raw")
        if calls == 1:
            assert info["calls"] == 1 and info["teacher_calls"] == 4
        shape = source.get_slice("stats.kernel").get_shape()
        assert all("stats." + key in source.keys() for key in ("bias", "center", "scale", "std"))
    key = f"{folder.name}/{path.name}"
    log = OUTPUT / "logs" / f"{folder.name}_{variant}.log"
    with log.open("w") as stream:
        subprocess.run(
            [
                *PYTHON,
                REPOSITORY_ROOT / "scripts/storage/upload_checkpoint.py",
                path,
                "--bucket",
                "checkpoints",
                "--key",
                key,
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    assert any(message in log.read_text() for message in ("same size", "verified size"))
    return dict(
        source="flux2" if name == "production" else name,
        calls=calls,
        weights=info["weights"],
        key=key,
        bytes=path.stat().st_size,
        step=info["step"],
        projection=shape,
    )


def evaluate(gpu: int, jobs: Queue) -> None:
    while True:
        try:
            name, calls, medium = jobs.get_nowait()
        except Empty:
            return
        label = ("base4" if calls == 4 else "rf1") + ("_medium" if medium else "_high")
        output = OUTPUT / name / label
        if (output / "scores.json").exists():
            continue
        command = [
            *PYTHON,
            Path(__file__).with_name("qwen_axis.py"),
            "--release",
            name,
            "--calls",
            str(calls),
        ]
        if medium:
            command.append("--medium")
        log = OUTPUT / "logs" / f"{name}_{label}.log"
        print(gpu, name, label, flush=True)
        with log.open("w") as stream:
            subprocess.run(
                command,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        assert (output / "scores.json").is_file()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bases-only", action="store_true")
    args = parser.parse_args()
    (OUTPUT / "logs").mkdir(exist_ok=True, parents=True)
    steps = (4,) if args.bases_only else (4, 1)
    with ThreadPoolExecutor(4) as pool:
        futures = [
            pool.submit(verify, name, calls, variant)
            for name in VAES
            for calls in steps
            for variant in ("final", "raw")
        ]
        manifest = [job.result() for job in futures]
    print("Verified", len(manifest), flush=True)
    (OUTPUT / ("bases.json" if args.bases_only else "checkpoints.json")).write_text(
        json.dumps(manifest, indent=2)
    )
    if args.bases_only:
        return
    jobs = Queue()
    for calls, medium in [(4, False), (4, True), (1, False), (1, True)]:
        for name in VAES:
            jobs.put((name, calls, medium))
    with ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(evaluate, gpu, jobs) for gpu in range(8)]
        for job in futures:
            job.result()
    results = {
        name: {
            p.parent.name: json.loads(p.read_text()) for p in (OUTPUT / name).glob("*/scores.json")
        }
        for name in VAES
    }
    assert all(len(rows) == 4 for rows in results.values())
    (OUTPUT / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
