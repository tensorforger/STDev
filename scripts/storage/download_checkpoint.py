"""
Downloads a run's checkpoint from R2 (`checkpoints/<run>/<file>`) into `outputs/training/<run>/checkpoints/`.

Usage: python scripts/storage/download_checkpoint.py --run flux_pretrain_v1 [--file checkpoint_000129590.pt] [--list]
"""

import argparse
import sys

from stdev.paths import TRAINING_RUNS_DIRECTORY
from stdev.storage.checkpoints import download_checkpoint, list_remote_checkpoints


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--file", default=None, help="checkpoint file name, default: the newest")
    parser.add_argument("--list", action="store_true")
    arguments = parser.parse_args()
    remote_files = list_remote_checkpoints(arguments.run)
    if arguments.list:
        print("\n".join(remote_files) or "no checkpoints")
        return
    if not remote_files and arguments.file is None:
        sys.exit(f"No checkpoints of {arguments.run} in the bucket")
    file_name = arguments.file or remote_files[-1]
    destination = TRAINING_RUNS_DIRECTORY / arguments.run / "checkpoints" / file_name
    print(download_checkpoint(arguments.run, file_name, destination))


if __name__ == "__main__":
    main()
