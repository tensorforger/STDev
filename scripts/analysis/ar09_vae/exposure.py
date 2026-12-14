"""Reconstruct which 4KLSDB rows contributed to completed AR09 optimizer updates."""

import argparse
import ast
import json

import numpy as np

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar09_vae" / "runs"
OUTPUT = RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae"
ROWS = 49691


def draws(name: str, indices: list[int]) -> dict:
    """Replay random draws for four ordered dataloader workers and ignore the warmup batch."""
    code = (PHASE / f"run_{name}.py").read_text()
    assert "num_workers=4" in code and "batch = next(stream).cuda()" in code
    tree = ast.parse(code)
    constants = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("BATCH", "SEED", "SIZE", "EXCLUDED_ROWS")
    }
    config = json.loads((OUTPUT / f"run_{name}" / "train.json").read_text())
    steps = config["steps"]
    batch = constants["BATCH"]
    assert steps * batch == config["samples"] and steps % 4 == 0
    limit = 1025 - constants["SIZE"]
    seed = constants["SEED"]
    excluded = constants.get("EXCLUDED_ROWS", ())
    total = np.zeros(ROWS, dtype=np.int64)
    warm = []
    changed = 0
    for worker in range(4):
        generator = np.random.default_rng([seed, worker])
        redraw = np.random.default_rng([seed, worker, 91874])
        if worker == 0:
            for _ in range(batch):
                index = generator.integers(ROWS)
                while index in excluded:
                    index = redraw.integers(ROWS)
                warm.append(int(index))
                generator.integers(limit, size=2)
        for _ in range(steps // 4 * batch):
            index = generator.integers(ROWS)
            if index in excluded:
                changed += 1
                while index in excluded:
                    index = redraw.integers(ROWS)
            total[index] += 1
            generator.integers(limit, size=2)
    assert total.sum() == config["samples"]
    counts = {index: int(total[index]) for index in indices}
    return dict(
        seed=seed,
        steps=steps,
        samples=config["samples"],
        redraws=changed,
        counts=counts,
        affected=sum(counts.values()),
        warmup=warm,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    args = parser.parse_args()
    base = ANALYSIS_OUTPUTS_DIRECTORY / "ar09_vae" / "overlap"
    base.mkdir(exist_ok=True, parents=True)
    for name in args.models:
        record = draws(name, sorted(set(args.rows)))
        (base / f"exposure_{name}.json").write_text(json.dumps(record, indent=2))
        print(
            name,
            record["affected"],
            record["samples"],
            record["redraws"],
            record["counts"],
            flush=True,
        )


if __name__ == "__main__":
    main()
