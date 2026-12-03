"""
Trains one ar07 run: the run file defines `CONFIG = RunConfig(...)` (see `core.py`), there is no run class.

Usage: python research/ar07_mean_bases/train.py research/ar07_mean_bases/runs/run_<ID>.py [--smoke]
"""

import argparse
import time
from pathlib import Path

from core import load_run_config, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_file", type=Path)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    config = load_run_config(arguments.run_file.stem)
    start_time = time.perf_counter()
    train(config, smoke_mode=arguments.smoke)
    print(f"{config.run_name}: training finished in {time.perf_counter() - start_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
