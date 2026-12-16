"""Audit training exposure and paired endpoint losses on independent mixed RGBA data."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.cache import read_rows
from stdev.pipelines.ayvae.scaling import DATA, ROOT, AyUpscaler, config

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "ayvae_scaling"


def interval(differences: np.ndarray, weights: np.ndarray) -> list[float]:
    """Paired image bootstrap with fixed models, sampler draws and target-token weighting."""
    rng = np.random.default_rng(1203)
    means = []
    for _ in range(20):
        selection = rng.integers(len(weights), size=(100, len(weights)))
        means.extend(np.average(differences[selection], weights=weights[selection], axis=1))
    return np.quantile(means, [0.025, 0.975]).tolist()


def measurements(root: Path, index: int) -> dict:
    assert (root / "training_done").exists()
    history = [json.loads(line) for line in (root / "curve.jsonl").read_text().splitlines()]
    last = history[-1]
    rows = read_rows(root / "subset.jsonl")
    assert len(rows) == last["unique"]
    with torch.device("meta"):
        params = sum(p.numel() for p in AyUpscaler(config(index)).parameters())
    return dict(
        index=index,
        parameters=params,
        seconds=last["seconds"],
        steps=last["step"],
        examples=last["images"],
        unique=len(rows),
        reuse=last["images"] / len(rows),
        tokens=last["tokens"],
        token_reuse=last["tokens"] / sum(row.tokens for row in rows),
        tokens_s=last["tokens"] / last["seconds"],
        peak_gib=last["peak"],
        shapes=len({(r.height, r.width) for r in rows}),
        corruption=sum(r.variant != "bilinear" for r in rows) / len(rows),
        hff=np.mean([r.hff for r in rows]),
        **dict(Counter(r.name for r in rows)),
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    test = read_rows(DATA / "test.jsonl")
    weights = np.array([row.tokens for row in test])
    used = {
        r.digest
        for key in ["test", "validation", "calibration", "records_0"]
        for r in read_rows(DATA / f"{key}.jsonl")
    }
    sources = np.array([row.name for row in test])
    outputs = []
    losses = []
    references = []
    for index in range(8):
        root = ROOT / str(index)
        result = measurements(root, index)
        keys = {row.digest for row in read_rows(root / "subset.jsonl")}
        assert len(keys - used) == result["unique"]
        used.update(keys)
        for label in ("linear", "raw", "ema"):
            scores = np.load(root / f"test_{label}.npy")
            mse = scores @ np.array([2.0, 1.0]) / 3
            result[label] = np.average(mse, weights=weights)
            if label == "linear":
                references.append(mse)
            if label == "raw":
                losses.append(mse)
                result["rgb"], result["alpha"] = np.average(scores, weights=weights, axis=0)
                for name in sorted(set(sources)):
                    selected = sources == name
                    result[f"{name}_loss"] = np.average(mse[selected], weights=weights[selected])
        axis = root / "axis.json"
        if axis.exists():
            result.update(json.loads(axis.read_text()))
        outputs.append(result)
    assert np.allclose(references, references[0])
    best = int(np.argmin([row["raw"] for row in outputs]))
    for index, result in enumerate(outputs):
        result["delta_low"], result["delta_high"] = interval(losses[index] - losses[best], weights)
        print(json.dumps(result), flush=True)
    with (OUT / "summary.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=list(outputs[0]))
        writer.writeheader()
        writer.writerows(outputs)


if __name__ == "__main__":
    main()
