"""Render compact AR12 Markdown tables from the persistent Axis score ledger."""

import argparse
import json
from pathlib import Path

from stdev.paths import RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar12_taiga"


def frontier(rows: list[dict]) -> set[str]:
    """Exact two-dimensional frontier within one encoder."""
    result = set()
    for point in rows:
        chosen = (point["latency_ms"], point["patch_fid"])
        if not any(
            row["latency_ms"] <= chosen[0]
            and row["patch_fid"] <= chosen[1]
            and (row["latency_ms"], row["patch_fid"]) != chosen
            for row in rows
        ):
            result.add(point["key"])
    return result


def display(row: dict) -> str:
    return (
        f"{row['patch_fid']:.4f} | {row['fid']:.3f} | {row['psnr']:.2f} | "
        f"{row['color_bias']:.2f} | {row['gradient_rms_ratio']:.3f} | {row['latency_ms']:.3f}"
    )


def reference(rows: list[dict], all_points: bool) -> None:
    for source in ("h3", "flux"):
        selected = [
            r for r in rows if r["source"] == source and r["reference"] and not r["variant"]
        ]
        efficient = frontier(selected)
        print("| Reference | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Frontier |")
        print("|---|---:|---:|---:|---:|---:|---:|---|")
        for item in sorted(selected, key=lambda r: r["latency_ms"]):
            best = item["key"] in efficient
            if all_points or best or item["key"] == source + "_stock":
                print(f"| {item['key']} | {display(item)} | {'yes' if best else ''} |")
        print()


def experiment(rows: list[dict], numbers: list[int], variant: str) -> None:
    print(
        "| Run | Source | Parent | Change | Patch FID ↓ | FID ↓ | PSNR ↑ | Bias ↓ | Texture | ms ↓ | Updates |"
    )
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for number in numbers:
        key = f"run_{number:04d}"
        path = PHASE / "runs" / f"{key}.py"
        item = next((r for r in rows if r["name"] == key and r["variant"] == variant), None)
        if not item:
            print(f"| {number:04d} | | | No measurement | | | | | | | |")
            continue
        parent = read_parent(path)
        line = f"[{number:04d}](runs/{key}.py)"
        change = item["label"].removeprefix(f"#{number:04d} ")
        print(
            f"| {line} | {item['source']} | {parent} | {change} | {display(item)} | {item['steps']:,} |"
        )


def read_parent(path: Path) -> str:
    """Read the comparison parent from the declarative run file without importing the model."""
    import ast

    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "parent":
            value = ast.literal_eval(node.value)
            return f"{value:04d}" if value is not None else "–"
    return "–"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("numbers", nargs="*", type=int)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--variant", default="")
    args = parser.parse_args()
    rows = json.loads((PHASE / "results.json").read_text())
    if not args.numbers:
        reference(rows, args.all)
    else:
        experiment(rows, args.numbers, args.variant)


if __name__ == "__main__":
    main()
