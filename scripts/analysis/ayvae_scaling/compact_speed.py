"""Benchmark one-step latent generation on a single GPU without VAE or disk time."""

import statistics

import torch

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY
from stdev.pipelines.ayvae.compact import TAG, run
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor
from stdev.pipelines.ayvae.pretrain.config import write_json
from stdev.pipelines.ayvae.rf import RUN
from stdev.pipelines.ayvae.sampling import sample
from stdev.training.run_paths import training_run_paths


@torch.inference_mode()
def main() -> None:
    results = {}
    for name, weights in [(run(20, False), "ema"), (run(100, False), "raw"), (RUN, "ema")]:
        predictor = Predictor(training_run_paths(name).snapshots / "final.safetensors", weights)
        for batch in (1, 4):
            source = torch.cat(
                [predictor.low[:batch].cuda(), predictor.alpha.expand(batch, -1, -1, -1)], 1
            )
            times = []
            for i in range(14):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                result = sample(
                    predictor.model,
                    source,
                    predictor.statistics,
                    calls=1,
                    shift=1.0,
                    correction=0.0,
                    hff_value=0.6,
                    guidance=1.5,
                )
                end.record()
                end.synchronize()
                if i >= 4:
                    times.append(start.elapsed_time(end) / batch)
            assert result.isfinite().all()
            results[f"{name}_{weights}_{batch}"] = statistics.median(times)
        del predictor
    print(results)
    write_json(ANALYSIS_OUTPUTS_DIRECTORY / TAG / "latency.json", results)


if __name__ == "__main__":
    main()
