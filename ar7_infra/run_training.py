import argparse
import time

from stdev.ar7.core import load_run_config, train


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trains a single autoresearch_7 run.")
    parser.add_argument("run_id", help="4 digit run ID, e.g. 0001")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    config = load_run_config(f"run_{arguments.run_id}")
    start_time = time.perf_counter()
    train(config, smoke_mode=arguments.smoke)
    print(f"{config.run_name}: training finished in {time.perf_counter() - start_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
