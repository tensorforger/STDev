"""Estimate matched changes across latent spaces with one shared weight per Axis image."""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import DATASETS, ROOT, compare


@dataclass(frozen=True)
class Measurement:
    value: float
    influence: np.ndarray

    def __sub__(self, other: "Measurement") -> "Measurement":
        """Subtract measurements over images in the same order."""
        if self.influence.shape != other.influence.shape:
            raise ValueError("Unpaired estimates")
        return Measurement(self.value - other.value, self.influence - other.influence)

    def result(self) -> dict:
        """Keep all 16 patches of the same image together in its influence."""
        return dict(
            change=self.value, se=float(np.std(self.influence, ddof=1) / len(self.influence) ** 0.5)
        )

    def percent(self) -> dict:
        """Transform a log contrast into a percentage, propagating its local uncertainty."""
        return dict(
            change=100 * math.expm1(self.value), se=100 * math.exp(self.value) * self.result()["se"]
        )


def combine(scores: list[Measurement], weights: list[float]) -> Measurement:
    if len(scores) != len(weights) or sum(weights) != 0:
        raise ValueError(weights)
    values = np.array([m.value for m in scores], dtype=np.float64)
    directions = np.stack([m.influence for m in scores])
    return Measurement(float(weights @ values), weights @ directions)


def observation(root: Path, name: str) -> dict[str, Measurement]:
    row = load_file(root / "influence" / f"{name}.safetensors")
    if (
        float(row["ridge"][0]) != 0
        or row["psnr"].shape != row["influence"].shape
        or row["psnr"].shape != (1000,)
    ):
        raise ValueError(name)
    value = float(row["patch_fid"][0])
    if value <= 0 or not np.isfinite(row["psnr"]).all() or not np.isfinite(row["influence"]).all():
        raise ValueError(name)
    psnr = float(row["psnr"].mean())
    return dict(
        patch_fid=Measurement(value, row["influence"]),
        log_fid=Measurement(math.log(value), row["influence"] / value),
        psnr=Measurement(psnr, row["psnr"] - psnr),
    )


def evaluate(numbers: list[int], eager: bool = False, minutes: list[int] | None = None) -> dict:
    """Use either two arms or the four combinations 00, 10, 01, 11, each with H3 then FLUX.2."""
    if (
        len(numbers) not in (2, 4)
        or any(n < 0 or n % 2 for n in numbers)
        or len(set(numbers)) != len(numbers)
    ):
        raise ValueError(
            "Choose two or four distinct H3 run IDs with a paired following FLUX.2 run"
        )
    assignments = {"B−A": [-1.0, 1.0]}
    if len(numbers) == 4:
        assignments = {
            "first": [-0.5, 0.5, -0.5, 0.5],
            "second": [-0.5, -0.5, 0.5, 0.5],
            "interaction": [1.0, -1.0, -1.0, 1.0],
        }
    times = [0] * len(numbers) if minutes is None else minutes
    if len(times) != len(numbers) or any(value < 0 for value in times) or (any(times) and eager):
        raise ValueError("Provide an optimized replay time per arm, using 0 for final weights")
    root = ROOT / DATASETS["axis"]
    scores = {}
    for offset, source in enumerate(("h3", "flux")):
        suffix = "" if eager else "_bfloat16_optimized_graph"
        checkpoints = [f"minute_{value:04d}" if value else "model" for value in times]
        labels = [
            f"run_{base + offset:04d}_{checkpoint}{suffix}_917"
            for base, checkpoint in zip(numbers, checkpoints, strict=True)
        ]
        for label in labels:
            metadata = json.loads((root / f"{label}.json").read_bytes())
            if (
                metadata["source"] != source
                or metadata["count"] != 1000
                or metadata["seed"] != 917
                or metadata["dataset"] != root.name
                or metadata["hff"] is not None
            ):
                raise ValueError(label)
        scores[source] = [observation(root, name) for name in labels]
        reference = compare(root, *labels[:2])
        for key, target in (("patch_fid", "patch_fid_local_se"), ("psnr", "psnr_se")):
            test = (scores[source][1][key] - scores[source][0][key]).result()
            if (
                abs(reference[target] - test["se"]) > 1e-10
                or abs(reference[key + "_difference"] - test["change"]) > 1e-10
            ):
                raise ArithmeticError(f"Paired estimator mismatch for {key}")
    results = {}
    for label, weights in assignments.items():
        by_source = {}
        for source, rows in scores.items():
            by_source[source] = {k: combine([r[k] for r in rows], weights) for k in rows[0]}
        by_source["flux_minus_h3"] = {
            key: by_source["flux"][key] - by_source["h3"][key] for key in by_source["h3"]
        }
        results[label] = {
            name: dict(
                patch_fid=terms["patch_fid"].result(),
                relative=terms["log_fid"].percent(),
                psnr=terms["psnr"].result(),
            )
            for name, terms in by_source.items()
        }
    report = dict(arms=numbers, eager=eager, weights=assignments, results=results)
    if any(times):
        report["minutes"] = times
    return report


def render(report: dict, labels: list[str] | None = None) -> str:
    """Render one row per contrast with covariance retained between both latent spaces."""
    lines = [
        "| Contrast | H3 Δ FIDₚ | FLUX.2 Δ FIDₚ | H3 % | FLUX.2 % | Ratio difference % | H3 Δ dB | FLUX.2 Δ dB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, (name, rows) in enumerate(report["results"].items()):
        values = [labels[index] if labels else name]
        for metric, places in (("patch_fid", 4), ("relative", 2), ("psnr", 3)):
            for source, entry in rows.items():
                if metric != "relative" and source == "flux_minus_h3":
                    continue
                point = entry[metric]
                values.append(f"{point['change']:+.{places}f} ± {point['se']:.{places}f}")
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="+")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--minutes", type=int, nargs="+", help="One value per arm. Use zero for final weights"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = evaluate(args.numbers, args.eager, args.minutes)
    print(json.dumps(report, indent=2, allow_nan=False) if args.json else render(report))
