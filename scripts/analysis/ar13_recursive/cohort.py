"""Compare chain lengths independently, with one vote per source and explicit fidelity changes."""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table import RUNS, originals, route_key


def category(record: dict) -> str:
    route = record["route"]
    if route["variant"]:
        return route["variant"][1:]
    if route["source"] == "ay":
        return "ay" + str(route["factor"])
    return str(route["factor"])


def summarize(records: list[dict], controls: dict) -> dict:
    """Aggregate matched patch-FID ratios, keeping direct Ay, 1× and corruption results separate."""
    groups = defaultdict(list)
    sources = defaultdict(set)
    psnr, lpips, latency = [], [], []
    for record in records:
        route = record["route"]
        control = controls[route_key(record)]
        label = category(record)
        ratio = record["patch_fid"] / control["patch_fid"]
        groups[label].append(ratio)
        sources[label].add(route["source"])
        if label in ("2", "4"):
            psnr.append(record["psnr"] - control["psnr"])
            lpips.append(record["alex_lpips"] - control["alex_lpips"])
            latency.append(record["latency_ms"])
    result = {key: 100 * (statistics.geometric_mean(values) - 1) for key, values in groups.items()}
    if sources["2"] and sources["2"] == sources["4"]:
        result["both"] = 100 * (statistics.geometric_mean(groups["2"] + groups["4"]) - 1)
    if psnr:
        result["delta_psnr"] = statistics.mean(psnr)
        result["delta_lpips"] = statistics.mean(lpips)
        result["latency"] = statistics.mean(latency)
    return result


def compare(numbers: list[int]) -> str:
    controls = originals()
    items = []
    seen = None
    for number in numbers:
        folder = RUNS / f"run_{number:04d}"
        plan = json.loads((folder / "plan.json").read_text())
        training = json.loads((folder / "training.json").read_text())
        if training["initial"]["ayvae"] != training["final"]["ayvae"]:
            raise ValueError(f"AyVAE changed in {number}")
        results = json.loads((folder / "benchmark/metrics.json").read_text())["results"]
        cases = {route_key(row) for row in results}
        if seen is not None and seen != cases:
            raise ValueError("Aggregate tables require matching test cases")
        seen = cases
        values = summarize(results, controls)
        first = f"{number:04d}"
        parent = "stock" if plan["parent"] is None else f"{plan['parent']:04d}"
        items.append(([first, parent, plan["label"]], values, training["seconds"] / 60))
    labels = [
        k
        for k in (
            "1",
            "2",
            "4",
            "both",
            "ay2",
            "ay4",
            "cycle",
            "noisy",
            "double",
            "delta_psnr",
            "delta_lpips",
            "latency",
        )
        if k in items[0][1]
    ]
    names = {
        "1": "1×",
        "2": "2×",
        "4": "4×",
        "both": "2× & 4×",
        "ay2": "Ay 2×",
        "ay4": "Ay 4×",
        "delta_psnr": "Δ PSNR",
        "delta_lpips": "Δ LPIPS",
        "latency": "ms",
    }
    headers = ["Run", "Parent", "Change", *[names.get(k, k) for k in labels], "Train min"]
    lines = ["| " + " | ".join(headers) + " |", "|---|---|---|" + "---:|" * (len(headers) - 3)]
    for prefix, values, minutes in items:
        cells = list(prefix)
        for key in labels:
            item = values[key]
            style = {"delta_psnr": "+.2f", "delta_lpips": "+.4f", "latency": ".1f"}.get(key)
            cells.append(format(item, style) if style else f"{item:+.1f}%")
        lines.append("| " + " | ".join([*cells, f"{minutes:.1f}"]) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("numbers", type=int, nargs="+")
    args = parser.parse_args()
    print(compare(args.numbers))


if __name__ == "__main__":
    main()
