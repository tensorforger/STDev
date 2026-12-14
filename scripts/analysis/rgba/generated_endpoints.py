"""Replay the very same generated layers with byte-level opacity corrections."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

PHASE = RESEARCH_DIRECTORY / "ar10_rgba"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(PHASE / "learnability"))
from endpoints import MODES, dark_region, output_levels
from probe import DATASET, ROOT, decode, identity, vae_for, write_json
from scores import evaluate_layers, evaluation_reference, extract, network

OUT = ANALYSIS_OUTPUTS_DIRECTORY / "rgba" / "generated_endpoints"


@torch.no_grad()
def measure(name: str, seed: int) -> None:
    directory = ROOT / "layers" / str(seed) / name
    report = json.loads((directory / "metrics.json").read_text())
    path = directory / "predictions.pt"
    output = OUT / str(seed) / (name + ".json")
    output.parent.mkdir(exist_ok=True, parents=True)
    model, digest = vae_for(name)
    assert digest == report["weights"]
    settings = dict(
        name=name,
        seed=seed,
        weights=digest,
        predictions=identity(path),
        updates=report["training"]["points"]["matched"]["steps"],
        hff=None,
        sampler="Euler",
        steps=report["results"]["matched"]["steps"],
    )
    if output.exists():
        assert json.loads(output.read_text())["settings"] == settings
        return
    predictions = torch.load(path, weights_only=True, map_location="cpu")
    layers = decode(model, predictions["latents"].cuda(), None)
    assert layers.shape == (2368, 128, 128, 4)
    net = network("cuda")
    real = evaluation_reference(BENCHMARK_DATA_DIRECTORY / DATASET)
    opacity = layers[..., 3].numpy().copy()
    dark = np.stack([dark_region(x) for x in opacity])
    record = dict(settings=settings, results={})
    for mode in MODES:
        changed = output_levels(opacity, dark, mode)
        layers[..., 3] = torch.from_numpy(changed)
        features = extract(layers, predictions["labels"], net)
        scores = evaluate_layers(real, features)
        if mode == "recorded":
            for metric in ("fid", "alpha_fid", "kid", "alpha_kid"):
                expected = report["results"]["matched"][metric]
                assert abs(scores[metric] - expected) < 2e-5, (metric, scores[metric], expected)
        scores.update(
            nonempty=float((changed > 0).mean()),
            erased=float(((opacity > 0) & (changed == 0)).mean()),
        )
        record["results"][mode] = scores
        print(
            name,
            mode,
            *(round(scores[key], 5) for key in ("fid", "alpha_fid", "nonempty", "erased")),
            flush=True,
        )
    write_json(output, record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--seed", type=int, default=910)
    args = parser.parse_args()
    for name in args.names:
        measure(name, args.seed)


if __name__ == "__main__":
    main()
