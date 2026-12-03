"""
Checks that this machine is ready for a task: GPUs, torch / CUDA, the stdev package, `.env` variables, weights of the
requested groups, data directories and free disk. Prints one line per check and exits non-zero on any failure.

Usage: python scripts/setup/preflight.py --group flux2 [--s3] [--data data/training/flux2_4klsdb_20k ...]
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import torch

from stdev.paths import DATA_DIRECTORY, OUTPUTS_DIRECTORY, REPOSITORY_ROOT
from stdev.storage.environment import S3_VARIABLES, missing_variables
from stdev.weights import GROUPS, weights_of_group

BYTES_PER_GIGABYTE = 1024**3
MINIMUM_FREE_DISK_GIGABYTES = 100


def report(name: str, passed: bool, detail: str, failures: list[str]) -> None:
    print(f"[{'ok' if passed else 'FAIL'}] {name}: {detail}", flush=True)
    if not passed:
        failures.append(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", action="append", default=[], choices=GROUPS)
    parser.add_argument("--s3", action="store_true", help="require S3 credentials (checkpoint upload)")
    parser.add_argument("--data", nargs="*", type=Path, default=[], help="data directories that must exist")
    arguments = parser.parse_args()
    failures: list[str] = []

    gpu_count = torch.cuda.device_count()
    gpu_names = sorted({torch.cuda.get_device_name(index) for index in range(gpu_count)})
    report("gpus", gpu_count > 0, f"{gpu_count} x {', '.join(gpu_names) or 'none'}", failures)
    report("torch", torch.cuda.is_available(), f"{torch.__version__}, CUDA {torch.version.cuda}", failures)

    missing_hf = missing_variables(("HF_TOKEN",))
    report("hf_token", not missing_hf, "set" if not missing_hf else "HF_TOKEN missing in .env (gated repos)", failures)
    if arguments.s3:
        missing_s3 = missing_variables(S3_VARIABLES)
        report("s3", not missing_s3, "set" if not missing_s3 else f"missing {', '.join(missing_s3)}", failures)

    for group in arguments.group:
        for weight in weights_of_group(group):
            report(f"weights {weight.name}", weight.is_present, str(weight.local_directory), failures)

    for data_path in arguments.data:
        path = data_path if data_path.is_absolute() else REPOSITORY_ROOT / data_path
        report(f"data {data_path}", path.exists(), "present" if path.exists() else "missing", failures)

    for directory in (DATA_DIRECTORY, OUTPUTS_DIRECTORY):
        directory.mkdir(parents=True, exist_ok=True)
        free_gigabytes = shutil.disk_usage(directory).free / BYTES_PER_GIGABYTE
        report(
            f"disk {directory.name}",
            free_gigabytes >= MINIMUM_FREE_DISK_GIGABYTES,
            f"{free_gigabytes:.0f} GB free",
            failures,
        )

    report("cpu", True, f"{os.cpu_count()} cores", failures)
    if failures:
        sys.exit(f"{len(failures)} check(s) failed: {', '.join(failures)}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
