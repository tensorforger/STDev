"""Check raw AyVAE velocities across noise levels on q006's 32 reserved RGBA pairs."""

import argparse

import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, PAIR_CACHE_DIRECTORY
from stdev.pipelines.ayvae.cache import read_rows, standardized
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor
from stdev.pipelines.ayvae.pretrain.config import RUN, write_json
from stdev.pipelines.ayvae.pretrain.stream import load_pair
from stdev.training.run_paths import training_run_paths


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    args = parser.parse_args()
    directory = PAIR_CACHE_DIRECTORY / "q006_143062"
    rows = read_rows(directory / "rows.jsonl")[512:]
    assert len(rows) == 32
    filename = "hour_48.safetensors" if args.run == RUN else "final.safetensors"
    predictor = Predictor(training_run_paths(args.run).snapshots / filename, "raw")
    levels = (1.0, 0.999, 0.99, 0.95, 0.90, 15 / 19, 0.68, 5 / 9, 0.43, 5 / 17, 0.15)
    errors = []
    for i, row in enumerate(rows):
        source, target, hff = standardized(load_pair(directory, row, False), predictor.statistics)
        generator = torch.Generator(device="cuda").manual_seed(9700 + i)
        noise = torch.randn(target.shape, device="cuda", generator=generator)
        values = []
        for level in levels:
            sigma = torch.tensor([level], device="cuda")
            velocity = predictor.model(
                target.lerp(noise, level).bfloat16(),
                sigma,
                source.bfloat16(),
                torch.zeros_like(hff),
                torch.zeros_like(hff, dtype=torch.bool),
            )
            mse = (velocity.float() - (noise - target)).square()
            values.append(torch.stack((mse.mean(), mse[:, :32].mean(), mse[:, 32:].mean())))
        errors.append(torch.stack(values))
    scores = torch.stack(errors)
    assert scores.isfinite().all()
    write_json(
        ANALYSIS_OUTPUTS_DIRECTORY / args.run / "noise_probe.json",
        dict(levels=levels, digests=[row.digest for row in rows], results=scores.tolist()),
    )
    print(args.run, scores.mean(0).tolist())


if __name__ == "__main__":
    main()
