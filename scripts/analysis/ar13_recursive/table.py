"""Format matched score tables for the experiment log without touching previous measurements."""

import argparse
import json
from pathlib import Path

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_OUTPUTS_DIRECTORY

ANALYSIS = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"
RUNS = RESEARCH_OUTPUTS_DIRECTORY / "ar13_recursive"


def deployment_label(directory: str) -> str:
    """Distinguish independently exported checkpoints rendered through the same public loader."""
    return {
        "deployment": "",
        "replay_r0003": "#0003",
        "trial5": "Round 5 · U0035",
        "trial6": "Round 5 · U0036",
        "trial7direct": "Round 7 · U0064",
        "trial7horizon": "Round 7 · U0068",
        "final": "Selected",
    }.get(directory, directory.replace("_", " "))


def route_key(row: dict) -> tuple:
    settings = row["route"]
    source, factor = settings["source"], settings["factor"]
    return (
        row["dataset"],
        row["count"],
        source,
        factor,
        settings["calls"] if source != "ay" else 0,
        settings["size"] if factor > 1 else 0,
        settings["variant"],
        settings["seed"],
    )


def records(folder: Path) -> list[dict]:
    items = []
    for path in sorted(folder.rglob("*.json")):
        if path.name == "metrics.json":
            continue
        value = json.loads(path.read_text())
        if isinstance(value, dict) and "route" in value and "patch_fid" in value:
            items.append(value)
    return items


def originals() -> dict[tuple, dict]:
    return {
        route_key(row): row
        for row in records(ANALYSIS / "references")
        if row["route"]["translator"] is None and row["route"]["upscaler"] is None
    }


def describe(row: dict) -> str:
    config = row["route"]
    return f"{config['source']} {config['factor']}×" + (
        " " + config["variant"][1:] if config["variant"] else ""
    )


def comparison(runs: list[int]) -> str:
    controls = originals()
    rows = [
        "| Run | Parent | Change | Inputs | Patch FID | Stock | Δ | PSNR | LPIPS | ms | Train min |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for number in runs:
        folder = RUNS / f"run_{number:04d}"
        plan = json.loads((folder / "plan.json").read_text())
        results = json.loads((folder / "benchmark/metrics.json").read_text())["results"]
        training = json.loads((folder / "training.json").read_text())
        if training["initial"]["ayvae"] != training["final"]["ayvae"]:
            raise ValueError("AyVAE changed")
        parent = "stock" if plan["parent"] is None else f"{plan['parent']:04d}"
        for index, row in enumerate(results):
            key = route_key(row)
            ref = controls.get(key)
            value = row["patch_fid"]
            before, change = (
                ("—", "—")
                if ref is None
                else (f"{ref['patch_fid']:.4f}", f"{100 * (value / ref['patch_fid'] - 1):+.1f}%")
            )
            info = f"{number:04d} | {parent} | {plan['label']}" if index == 0 else " | | "
            duration = f"{training['seconds'] / 60:.1f}" if index == 0 else ""
            rows.append(
                f"| {info} | {describe(row)} | {value:.4f} | {before} | {change} | "
                f"{row['psnr']:.2f} | {row['alex_lpips']:.4f} | {row['latency_ms']:.1f} | {duration} |"
            )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=int)
    args = parser.parse_args()
    print(comparison(args.runs))


if __name__ == "__main__":
    main()
