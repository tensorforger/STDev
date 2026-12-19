"""Compare raw AyVAE production snapshots on the original scaling validation draws."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.cache import SOURCES, Row, read_rows
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor
from stdev.pipelines.ayvae.pretrain.config import RUN, TRAIN_SECONDS, read_json, write_json
from stdev.pipelines.ayvae.scaling import DATA, ROOT
from stdev.training.run_paths import training_run_paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit import OUT, predict
from summarize import interval
from validate import inputs, score

DESTINATION = ANALYSIS_OUTPUTS_DIRECTORY / RUN / "validation"


def evaluate(snapshot: Path, rows: list[Row]) -> tuple[dict, np.ndarray]:
    """Replay the eight contiguous partitions with their original noise and HFF masks."""
    predictor = Predictor(snapshot, "raw")
    statistics = load_file(DATA / "stats.safetensors", device="cuda")
    for key, value in statistics.items():
        if not torch.equal(value, predictor.statistics[key]):
            raise ValueError(f"Calibration mismatch for {key}")
    linear = np.load(ROOT / "7" / "linear.npy")
    if linear.shape != (1024, 2) or len(rows) != 1024:
        raise ValueError("Expected the 1,024-pair validation set")
    parts = []
    for rank in range(8):
        section = slice(128 * rank, 128 * (rank + 1))
        values = inputs(rows[section], statistics, 101 + rank)
        np.testing.assert_array_equal(score(None, values), linear[section])
        parts.append(score(predictor.model, values))
        del values
        print(snapshot.name, rank + 1, "of 8", parts[-1].mean(axis=0), flush=True)
    scores = np.concatenate(parts)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite velocity errors")
    metadata = predictor.metadata
    metadata["parameters"] = sum(p.numel() for p in predictor.model.parameters())
    return metadata, scores


def projections(million: float, billion: float, seconds: float) -> dict[str, float]:
    """Use measured token counts and the production schedule fraction in the archived fit."""
    scenarios = read_json(OUT / "fit.json")["scenarios"]
    return {
        name: float(
            predict(
                np.array(scenarios[name]["parameters"]),
                np.asarray(million),
                np.asarray(billion),
                seconds / TRAIN_SECONDS,
            )
        )
        for name in ("main", "late")
    }


def summarize(metadata: dict, scores: np.ndarray, rows: list[Row]) -> dict:
    weights = np.array([row.tokens for row in rows])
    sources = np.array([row.name for row in rows])
    rgb, alpha = np.average(scores, axis=0, weights=weights)
    combined = scores @ np.array([2, 1]) / 3
    reference = np.load(ROOT / "7" / "linear.npy") @ np.array([2, 1]) / 3
    return dict(
        step=metadata["step"],
        seconds=metadata["seconds"],
        tokens=metadata["tokens"],
        parameters=metadata["parameters"],
        pairs=len(rows),
        weights="raw",
        linear=np.average(reference, weights=weights),
        rgb=rgb,
        alpha=alpha,
        loss=np.average(combined, weights=weights),
        by_source={
            name: np.average(combined[sources == name], weights=weights[sources == name])
            for name in SOURCES
        },
        projected=projections(
            metadata["parameters"] / 1e6, metadata["tokens"] / 1e9, metadata["seconds"]
        ),
    )


def compare(first: np.ndarray, last: np.ndarray, rows: list[Row]) -> dict:
    weights = np.array([row.tokens for row in rows])
    delta = (last.astype(float) - first) @ np.array([2, 1]) / 3
    return dict(
        difference=np.average(delta, weights=weights),
        paired_interval=interval(delta, weights),
        improved=int((delta < 0).sum()),
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path)
    arguments = parser.parse_args()
    rows = read_rows(DATA / "validation.jsonl")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    previous = None
    with SummaryWriter(training_run_paths(RUN).tensorboard / "validation") as writer:
        for snapshot in arguments.snapshots:
            metadata, scores = evaluate(snapshot, rows)
            result = summarize(metadata, scores, rows)
            step = result["step"]
            if previous is not None:
                previous_step, earlier = previous
                result["change"] = dict(from_step=previous_step, **compare(earlier, scores, rows))
            previous = (step, scores)
            np.save(DESTINATION / f"raw_{step:09d}.npy", scores)
            write_json(DESTINATION / f"raw_{step:09d}.json", result)
            for key in ("loss", "rgb", "alpha"):
                writer.add_scalar("validation_raw/" + key, result[key], step)
            for key, value in result["by_source"].items():
                writer.add_scalar("validation_source/" + key, value, step)
            for key, value in result["projected"].items():
                writer.add_scalar("validation_projection/" + key, value, step)
            writer.flush()
            print(result, flush=True)


if __name__ == "__main__":
    main()
