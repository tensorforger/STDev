"""
Trains one research run file (`research/<phase>/runs/run_<ID>.py`) through the phase interface: `train(smoke_mode)`.

Usage: python research/infra/train_run.py research/ar03_flux2/runs/run_0007.py [--smoke]
"""

import argparse
import time
from pathlib import Path

from stdev.benchmark.run_files import load_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_file", type=Path)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    run = load_run(arguments.run_file)
    start_time = time.perf_counter()
    run.train(smoke_mode=arguments.smoke)
    print(f"{run.get_name()}: training finished in {time.perf_counter() - start_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
