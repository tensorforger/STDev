import sys
from functools import partial

import cv2
import torch
from torch.utils.tensorboard import SummaryWriter

from stdev.benchmark.image_quality import ImageBenchmarkSet
from stdev.pipelines.ayvae.compact import run
from stdev.pipelines.ayvae.pretrain.benchmark import Predictor, visual
from stdev.pipelines.ayvae.pretrain.config import AXIS, write_json
from stdev.pipelines.ayvae.pretrain.selection import selection
from stdev.pipelines.ayvae.sampling import sample
from stdev.training.run_paths import training_run_paths

cv2.setNumThreads(1)
paths = training_run_paths(run(int(sys.argv[1]), len(sys.argv) > 3))
label = sys.argv[2]
dest = paths.benchmarks / label / "visual" / "ema"
dest.mkdir(parents=True, exist_ok=True)
with torch.inference_mode(), SummaryWriter(str(paths.tensorboard / "visual" / label)) as writer:
    network = Predictor(
        paths.snapshots / (label + ".safetensors"),
        "ema",
        sampler=partial(sample, calls=1, shift=1.0, correction=0.0),
    )
    if len(sys.argv) > 3:
        print(network(torch.tensor([35, 141])).shape)
        network.sampler = partial(
            sample, calls=1, shift=1.0, correction=0.0, hff_value=0.7, guidance=1.5
        )
        print(network(torch.tensor([35, 141])).shape)
    else:
        d = visual(
            network,
            ImageBenchmarkSet(AXIS, (), 1000),
            dest,
            selection(paths),
            writer,
            "ema",
            network.metadata["step"],
        )
        write_json(
            dest / "metrics.json",
            dict(
                **d,
                active_hours=network.metadata["seconds"] / 3600,
                seed=0,
                shift=1.0,
                correction=0.0,
                sampler="Euler",
                step=network.metadata["step"],
                samples=30,
                hff="null",
                weights="ema",
                calls=1,
            ),
        )
